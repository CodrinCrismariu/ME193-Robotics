"""Adapt the upper Pocket acoustic transformer using aligned, teacher-generated speech.

Uses each released one-step sampler as-is (2M pointwise, 7M drifting). Mimi, the tokenizer, the noise
network, and the lower transformer layers are frozen. The exported file uses
the same tensor names and dtypes as the shipping ARM runtime.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"assets/teachers/pocket"))
from pocket_tts import TTSModel
from pocket_tts.models.text_chunking import prepare_text_prompt

def load_student(base,output):
    cfg=yaml.safe_load((base/"config.yaml").read_text(encoding="utf-8"))
    cfg["weights_path"]=str((base/"model.safetensors").resolve())
    cfg["flow_lm"]["lookup_table"]["tokenizer_path"]=str((base/"tokenizer.model").resolve())
    config=output/"training-config.yaml"
    config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    return TTSModel.load_model(config=config,sampler_decode_steps=1)

def read_wave(file,sr,device):
    samples,hz=sf.read(file,dtype="float32",always_2d=True)
    if hz!=sr or samples.shape[1]!=1: raise ValueError(f"Expected mono {sr} Hz audio in {file}")
    return torch.from_numpy(samples.T.copy())[None].to(device)

def train(a):
    torch.manual_seed(a.seed);random.seed(a.seed);torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True,exist_ok=True)
    model=load_student(a.base,a.out).to(a.device).eval()
    fl=model.flow_lm
    if fl.flow_type not in ("pointwise","drifting"):raise ValueError("Expected a shipping one-step sampler")
    model.requires_grad_(False)
    for module in [*fl.transformer.layers[-3:],fl.z_proj,fl.out_eos]:
        module.requires_grad_(True)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    rows=[json.loads(x) for x in a.manifest.read_text(encoding="utf-8").splitlines()]
    if any(r.get("split")!="train" or not r.get("words") for r in rows):
        raise ValueError("Only aligned and accepted training utterances may enter the student")
    if len(rows)<a.lines:raise ValueError(f"Need {a.lines} accepted lines; found {len(rows)}")
    rows=rows[:a.lines]
    with torch.no_grad():
        ref=model._encode_audio(read_wave(a.ref,model.sample_rate,a.device))
        if fl.insert_bos_before_voice:ref=torch.cat([fl.bos_before_voice,ref],axis=1)
        data=[]
        for row in rows:
            wave=read_wave(a.wavs/(row["id"]+".wav"),model.sample_rate,a.device)
            target=(model.mimi.encode_to_latent(wave)-fl.emb_mean)/fl.emb_std.clamp_min(1e-6)
            text,_=prepare_text_prompt(row["text"],model.config.pad_with_spaces_for_short_inputs,
                model.config.remove_semicolons,model.config.append_terminal_punctuation,
                model.config.capitalize_first_letter,model.config.replace_characters)
            data.append((target.cpu(),fl.conditioner.prepare(text).cpu()))
        anchor={k:v.detach().clone() for k,v in params.items()}
    optim=torch.optim.AdamW(params.values(),lr=a.lr,weight_decay=.01)
    def loss(row):
        target,tok=row
        target,tok=target.to(a.device),tok.to(a.device)
        prefix=torch.cat([ref,fl.conditioner(tok)],dim=1)
        seq=torch.cat([fl.bos_emb.reshape(1,1,-1),target],dim=1)
        z=fl.backbone(fl.input_linear(seq),prefix,seq,model_state=None)
        cond=z[:,:-1].reshape(-1,z.shape[-1])
        y=target.reshape(-1,target.shape[-1])
        draws=[]
        for _ in range(2):
            noise=torch.randn_like(y)*model.temp**.5
            sample=fl.flow_net(cond,noise)
            draws.append(noise+sample if fl.flow_type=="pointwise" else sample)
        # Energy score is a proper scoring rule for an implicit one-step distribution.
        n=lambda x: x.square().mean(dim=-1).clamp_min(1.e-10).sqrt()
        acoustic=(n(draws[0]-y)+n(draws[1]-y)-n(draws[0]-draws[1])).mean()/2
        logits=fl.out_eos(z).squeeze(-1)
        eos=.5*(F.softplus(logits[:,:-1]).mean()+F.softplus(-logits[:,-1:]).mean())
        return acoustic+.04*eos
    def audit():
        with torch.random.fork_rng(),torch.no_grad():
            torch.manual_seed(193)
            return float(torch.stack([loss(x) for x in data[:min(8,len(data))]]).mean())
    pre=audit()
    order=list(range(len(data)));idx=0
    for step in range(a.steps):
        optim.zero_grad()
        for _ in range(a.batch):
            if idx==0:random.shuffle(order)
            (loss(data[order[idx]])/a.batch).backward()
            idx=(idx+1)%len(order)
        regularizer=sum((p-anchor[k]).square().mean() for k,p in params.items())
        (.01*regularizer).backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.)
        optim.step()
        if step%50==0:print(step,flush=True)
    post=audit()
    if not np.isfinite([pre,post]).all():raise ValueError("Nonfinite acoustic loss")
    src=a.base/"model.safetensors"
    weights=load_file(str(src))
    with safe_open(str(src),framework="pt",device="cpu") as f:metadata=f.metadata()
    for k,p in params.items():
        weights[k]=p.detach().cpu().to(weights[k].dtype).contiguous()
    temp=a.out/"model.partial.safetensors"
    save_file(weights,str(temp),metadata=metadata)
    os.replace(temp,a.out/"model.safetensors")
    info=dict(base_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),rows=[r["id"] for r in rows],
       before=pre,after=post,steps=a.steps,trainable=sum(p.numel() for p in params.values()),
       flow_parameters=sum(p.numel() for p in fl.parameters()),sampler=fl.flow_type,
       checkpoint_sha256=hashlib.sha256((a.out/"model.safetensors").read_bytes()).hexdigest())
    (a.out/"training.json").write_text(json.dumps(info,indent=2))
    print({k:v for k,v in info.items() if k!="rows"})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ref",type=Path,default=ROOT/"assets/voice/private/reference.wav")
    p.add_argument("--wavs",type=Path,default=ROOT/"data/professor-action/teacher")
    p.add_argument("--manifest",type=Path,default=ROOT/"data/professor-action/accepted.jsonl")
    p.add_argument("--lines",type=int,default=32);p.add_argument("--steps",type=int,default=300)
    p.add_argument("--lr",type=float,default=2e-5);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=3)
    p.add_argument("--seed",type=int,default=193)
    train(p.parse_args())

