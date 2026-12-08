"""Adapt the last Pocket decoder stages on paired Qwen audio with fixed teacher latents."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from professor_action.train_voice import ROOT,load_student,read_wave
from pocket_tts.modules.stateful_module import init_states

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def patch(checkpoint,decoder,out):
    out.mkdir(parents=True,exist_ok=True);weights=load_file(str(checkpoint))
    with safe_open(str(checkpoint),framework="pt",device="cpu") as f:meta=f.metadata()
    for k,tensor in load_file(str(decoder)).items():
        if not k.startswith("mimi.decoder.") or tensor.shape!=weights[k].shape:raise ValueError("Wrong decoder patch")
        weights[k]=tensor.to(weights[k].dtype).contiguous()
    tmp=out/"model.partial.safetensors";save_file(weights,str(tmp),metadata=meta);tmp.replace(out/"model.safetensors")
    (out/"decoder-patch.json").write_text(json.dumps(dict(source_sha256=digest(checkpoint),decoder_sha256=digest(decoder),
                                                checkpoint_sha256=digest(out/"model.safetensors")),indent=2))

def train(a):
    torch.set_num_threads(a.threads);torch.manual_seed(889);random.seed(889)
    a.out.mkdir(parents=True,exist_ok=True)
    model=load_student(a.base,a.out).to(a.device).eval().requires_grad_(False)
    # Retain the original encoder, latent geometry and decoder architecture.
    for layer in list(model.mimi.decoder.model)[-7:]:layer.requires_grad_(True)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    ratio=round(model.mimi.encoder_frame_rate/model.mimi.frame_rate);hop=model.mimi.frame_size
    manifest=[json.loads(line) for line in a.manifest.read_text().splitlines()]
    rows=random.sample([r for r in manifest if r["split"]=="train" and r["accepted"] and r["seconds"]>=2.],a.lines)
    targets=[]
    with torch.no_grad():
        for r in rows:
            y=read_wave(a.wavs/(r["id"]+".wav"),model.sample_rate,a.device)
            z=model.mimi.encode_to_latent(y)
            targets.append((z.cpu(),y[:,0].cpu()))
    windows={n:torch.hann_window(n,device=a.device) for n in (320,640,1024)}
    def loss(pred,ref):
        terms=[]
        for n,window in windows.items():
            def stft(x):
                return torch.stft(x,n,n//4,n,window,center=False,return_complex=True).abs().clamp_min(2.e-4)
            x,y=stft(pred),stft(ref)
            # The corpus can contain sub-frame codec delay. Pool short time bands and
            # compare their magnitudes to preserve harmonics and formants without phase loss.
            xp,yp=[F.avg_pool1d(v,5,3) for v in (x,y)]
            conv=(xp-yp).square().mean().sqrt()/yp.square().mean().sqrt().clamp_min(.002)
            distribution=(xp.mean(-1).log()-yp.mean(-1).log()).abs().mean()
            terms.append(.55*conv+.45*distribution)
        return sum(terms)/len(terms)
    def evaluate(pair,position=None):
        z,y=pair
        available=min(z.shape[1],y.shape[1]//hop)
        size=min(26,available);start=random.randrange(available-size+1) if position is None else min(available-size,position)
        # Include preceding frames so each example is decoded in its actual context.
        lo=max(0,start-8);chunk=z[:,lo:start+size].to(a.device)
        state=init_states(model.mimi,1,(chunk.shape[1]+8)*ratio)
        pred=model.mimi.decode_from_latent(chunk,state)[:,0,(start-lo)*hop:(start-lo+size)*hop]
        ref=y[:,start*hop:(start+size)*hop].to(a.device)
        return loss(pred,ref)
    audit_rows=targets[:min(8,len(targets)//4)];train_rows=targets[len(audit_rows):]
    with torch.no_grad():before=float(torch.stack([evaluate(x,3) for x in audit_rows]).mean())
    optim=torch.optim.AdamW(params.values(),lr=a.lr,weight_decay=.001)
    for i in range(a.steps):
        optim.zero_grad()
        value=evaluate(random.choice(train_rows));value.backward();torch.nn.utils.clip_grad_norm_(params.values(),1.);optim.step()
        if i%100==0:print(i,float(value.detach()),flush=True)
    with torch.no_grad():after=float(torch.stack([evaluate(x,3) for x in audit_rows]).mean())
    if not np.isfinite([before,after]).all():raise ValueError("Non-finite decoder score")
    save_file({k:v.detach().cpu().contiguous() for k,v in params.items()},str(a.out/"decoder.safetensors"))
    (a.out/"training.json").write_text(json.dumps(dict(lines=len(rows),train_ids=[r["id"] for r in rows[len(audit_rows):]],
        validation_ids=[r["id"] for r in rows[:len(audit_rows)]],steps=a.steps,trainable=sum(p.numel() for p in params.values()),
        fixed_validation_before=before,fixed_validation_after=after,base_sha256=digest(a.base/"model.safetensors")),indent=2))
    print("held-out codec reconstruction",before,after,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True);tr=sub.add_parser("train");pa=sub.add_parser("patch")
    for name in ("base","manifest","wavs","out"):tr.add_argument("--"+name,type=Path,required=True)
    tr.add_argument("--device",default="cpu");tr.add_argument("--threads",type=int,default=2);tr.add_argument("--lines",type=int,default=256)
    tr.add_argument("--steps",type=int,default=550);tr.add_argument("--lr",type=float,default=2e-5)
    for name in ("checkpoint","decoder","out"):pa.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="train":train(a)
    else:patch(a.checkpoint,a.decoder,a.out)

