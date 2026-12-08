"""Distill Qwen's audible timbre into the shipping Pocket acoustic model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from librosa.filters import mel as mel_filter
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from professor_action.train_voice import ROOT,load_student,read_wave
from pocket_tts.data.audio_utils import end_on_pause
from pocket_tts.models.text_chunking import prepare_text_prompt
from pocket_tts.modules.stateful_module import init_states

class VoiceLoss:
    def __init__(self,folder,device):
        from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder
        from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
        cfg=json.loads((folder/"config.json").read_text())["speaker_encoder_config"]
        self.speaker=Qwen3TTSSpeakerEncoder(Qwen3TTSSpeakerEncoderConfig(**cfg))
        with safe_open(str(folder/"model.safetensors"),framework="pt",device="cpu") as f:
            weights={k.removeprefix("speaker_encoder."):f.get_tensor(k) for k in f.keys() if k.startswith("speaker_encoder.")}
        self.speaker.load_state_dict(weights);self.speaker.to(device).eval().requires_grad_(False)
        self.bank=torch.from_numpy(mel_filter(sr=24000,n_fft=1024,n_mels=128,fmin=0,fmax=12000)).to(device)
        self.hann=torch.hann_window(1024,device=device)
    def features(self,audio):
        y=F.pad(audio[:,None],(384,384),mode="reflect")[:,0]
        spec=torch.stft(y,1024,256,1024,self.hann,center=False,return_complex=True)
        spec=(spec.abs().square()+1e-9).sqrt()
        logmel=(self.bank@spec).clamp_min(1.e-5).log()
        emb=F.normalize(self.speaker(logmel.transpose(1,2)),dim=-1)
        # Compare the spectral envelope on audible frames; normalize absolute recording gain.
        weight=(logmel.exp().mean(1,keepdim=True)+1.e-6).detach()
        weight=weight/weight.sum(-1,keepdim=True)
        envelope=(logmel*weight).sum(-1)
        envelope=envelope-envelope.mean(-1,keepdim=True)
        # Autocorrelation of 40 ms frames captures voiced pitch and harmonic structure.
        x=F.avg_pool1d(audio[:,None],3,3)[:,0].unfold(-1,320,160)
        x=x-x.mean(-1,keepdim=True)
        corr=torch.fft.irfft(torch.fft.rfft(x,n=640).abs().square(),n=640)
        corr=corr[...,22:116]/corr[...,:1].clamp_min(.0001)
        voiced=(corr.amax(-1,keepdim=True).detach()-.2).clamp_min(0.)*x.square().mean(-1,keepdim=True).detach().sqrt()
        periodic=(corr*voiced).sum(1)/voiced.sum(1).clamp_min(.0001)
        return emb,envelope,periodic
    def compare(self,student,expected,real):
        e,s,p=self.features(student);te,ts,tp=expected
        goal=F.normalize(.6*te+.4*real,dim=-1)
        identity=(1-(e*goal).sum(-1)).mean()
        return identity+.09*F.smooth_l1_loss(s,ts)+.45*F.mse_loss(p,tp)

def train(a):
    torch.manual_seed(a.seed);random.seed(a.seed);torch.set_num_threads(a.threads)
    a.out.mkdir(exist_ok=True,parents=True)
    m=load_student(a.base,a.out).to(a.device).eval().requires_grad_(False);fl=m.flow_lm
    warm=load_file(str(a.start));m.load_state_dict(warm,strict=True);del warm
    for layer in [*fl.transformer.layers[-3:],fl.z_proj,fl.out_eos,fl.flow_net]:
        if layer is not None:layer.requires_grad_(True)
    fl.speaker_proj_weight.requires_grad_(True)
    params={k:p for k,p in m.named_parameters() if p.requires_grad}
    opt=torch.optim.AdamW(params.values(),lr=a.lr,weight_decay=.005)
    scorer=VoiceLoss(a.qwen,a.device)
    with torch.no_grad():
        real=read_wave(a.ref,m.sample_rate,a.device)
        speaker=scorer.features(real[:,0])[0]
        anchor_ids=[]
        if a.anchors and a.anchors.is_file():
            anchor_ids=[row["id"] for row in json.loads(a.anchors.read_text())]
            anchor=torch.cat([scorer.features(read_wave(a.wavs/(ident+".wav"),m.sample_rate,a.device)[:,0])[0] for ident in anchor_ids]).mean(0,keepdim=True)
            speaker=F.normalize(.5*speaker+.5*F.normalize(anchor,dim=-1),dim=-1)
        prepared=end_on_pause(real[0],m.sample_rate).unsqueeze(0)
        ref=m.mimi.encode_to_latent(prepared).detach()
    manifest=[json.loads(l) for l in a.manifest.read_text(encoding="utf8").splitlines()]
    if any(not r.get("accepted") or r.get("split")!="train" for r in manifest):raise ValueError("Expected accepted training-only lines")
    if len(manifest)<a.lines:raise ValueError(f"Need {a.lines} accepted lines, found {len(manifest)}")
    # Spread updates across old and new Qwen recordings. No test audio enters this list.
    rows=random.sample(manifest,a.lines)
    data=[]
    with torch.no_grad():
        for i,row in enumerate(rows):
            wave=read_wave(a.wavs/(row["id"]+".wav"),m.sample_rate,a.device)
            target=(m.mimi.encode_to_latent(wave)-fl.emb_mean)/fl.emb_std.clamp_min(1.e-6)
            text,_=prepare_text_prompt(row["text"],m.config.pad_with_spaces_for_short_inputs,
              m.config.remove_semicolons,m.config.append_terminal_punctuation,m.config.capitalize_first_letter,m.config.replace_characters)
            full_embedding=scorer.features(wave[:,0])[0]
            data.append((target.cpu(),fl.conditioner.prepare(text).cpu(),wave[0].cpu(),float((full_embedding*speaker).sum())))
        quality=np.asarray([item[3] for item in data])
        low,high=np.quantile(quality,[.1,.9])
        data=[(*item[:3],float(.55+.9*np.clip((item[3]-low)/max(high-low,.0001),0,1))) for item in data]
    def reference():
        s=F.linear(ref,fl.speaker_proj_weight)
        return torch.cat([fl.bos_before_voice,s],1) if fl.insert_bos_before_voice else s
    def features(prefix,prev):
        return fl.backbone(fl.input_linear(prev),prefix,prev,model_state=None).float()
    def sample(z,noise):
        d=fl.flow_net(z,noise)
        return d+noise if fl.flow_type=="pointwise" else d
    def voiced(x):
        ratio=round(m.mimi.encoder_frame_rate/m.mimi.frame_rate)
        state=init_states(m.mimi,len(x),(x.shape[1]+8)*ratio)
        return m.mimi.decode_from_latent(x*fl.emb_std+fl.emb_mean,state)[:,0]
    def step(utterance,audible,free):
        y,tok,w=(u.to(a.device) for u in utterance[:3]);prefix=torch.cat([reference(),fl.conditioner(tok)],1)
        bos=fl.bos_emb.reshape(1,1,-1)
        prev=torch.cat([bos,y],1)
        z=features(prefix,prev);noise=torch.randn_like(y)*m.temp**.5
        draw=sample(z[:,:-1].reshape(-1,z.shape[-1]),noise.reshape(-1,y.shape[-1])).reshape_as(y)
        if random.random()<.5:
            replace=torch.rand((1,len(y[0]),1),device=y.device)<.20
            prev=torch.cat([bos,torch.where(replace,draw.detach(),y)],1)
            z=features(prefix,prev)
            draw=sample(z[:,:-1].reshape(-1,z.shape[-1]),noise.reshape(-1,y.shape[-1])).reshape_as(y)
        n=lambda x:x.square().mean(-1).clamp_min(1.e-10).sqrt()
        second=sample(z[:,:-1].reshape(-1,z.shape[-1]),torch.randn_like(y).reshape(-1,y.shape[-1])*m.temp**.5).reshape_as(y)
        acoustic=(n(draw-y)+n(second-y)-n(draw-second)).mean()/2
        eos=fl.out_eos(z);loss=acoustic+.02*(F.softplus(eos[:,:-1]).mean()+F.softplus(-eos[:,-1:]).mean())
        stats=[float(acoustic.detach()),0.]
        if audible:
            length=min(draw.shape[1],a.window);offset=random.randint(0,max(0,draw.shape[1]-length))
            if free:
                # Generate the previous frames just as the native runtime does. Replay their
                # noise once under gradients, so feedback errors and timbre are audible to the loss.
                length=min(length,a.rollout);offset=0
                path=bos;noises=[]
                with torch.no_grad():
                    for _ in range(length):
                        v=features(prefix.detach(),path)[:,-1];eps=torch.randn_like(y[:,0])*m.temp**.5
                        item=sample(v,eps);noises.append(eps)
                        path=torch.cat([path,item[:,None]],1)
                ctx=features(prefix,path[:,:-1])
                signal=sample(ctx.reshape(-1,ctx.shape[-1]),torch.stack(noises,1).reshape(-1,y.shape[-1])).reshape(1,length,-1)
            else:signal=draw[:,offset:offset+length]
            target_wave=w[:,offset*m.mimi.frame_size:(offset+length)*m.mimi.frame_size]
            with torch.no_grad():expected=scorer.features(target_wave)
            perception=scorer.compare(voiced(signal),expected,speaker)
            loss=loss+a.perceptual*utterance[3]*perception
            stats[1]=float(perception.detach())
        return loss,stats
    total=[0.,0.];order=list(range(len(data)));cursor=0
    for k in range(a.steps):
        opt.zero_grad();metrics=[]
        for j in range(a.batch):
            if cursor==0:random.shuffle(order)
            loss,met=step(data[order[cursor]],audible=(j==0),free=(k%a.free_every==0))
            (loss/a.batch).backward();metrics.append(met)
            cursor=(cursor+1)%len(data)
        torch.nn.utils.clip_grad_norm_(params.values(),1.);opt.step()
        if k%50==0:print(k,metrics[0],flush=True)
        total=[t+m for t,m in zip(total,metrics[0])]
    weights=load_file(str(a.start))
    with safe_open(str(a.start),framework="pt",device="cpu") as f:metadata=f.metadata()
    for k,p in params.items():weights[k]=p.detach().cpu().to(weights[k].dtype).contiguous()
    tmp=a.out/"model.partial.safetensors";save_file(weights,str(tmp),metadata=metadata);os.replace(tmp,a.out/"model.safetensors")
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    info=dict(method="Qwen ECAPA identity, spectral envelope, periodicity, scheduled sampling, and replayed free rollouts",
        voice_training_anchors=anchor_ids,teacher_similarity_p10_p90=[float(low),float(high)],
        conditioning="real 5.55-second excerpt with Pocket end_on_pause",steps=a.steps,rows=[r["id"] for r in rows],
        trainable=sum(p.numel() for p in params.values()),warm_start_sha256=sha(a.start),reference_sha256=sha(a.ref),
        checkpoint_sha256=sha(a.out/"model.safetensors"),mean_energy_and_voice_loss=[v/a.steps for v in total])
    (a.out/"training.json").write_text(json.dumps(info,indent=2));print({k:v for k,v in info.items() if k!="rows"},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("base","start","out","wavs","manifest"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--qwen",type=Path,default=ROOT/"assets/voice/qwen-base");p.add_argument("--ref",type=Path,default=ROOT/"assets/voice/private/reference.wav")
    p.add_argument("--anchors",type=Path,default=ROOT/"data/professor-action/approved-teacher-anchors.json")
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=3);p.add_argument("--seed",type=int,default=509)
    p.add_argument("--lines",type=int,default=4000);p.add_argument("--steps",type=int,default=1250);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--lr",type=float,default=6e-6);p.add_argument("--perceptual",type=float,default=1.4)
    p.add_argument("--window",type=int,default=42);p.add_argument("--rollout",type=int,default=26);p.add_argument("--free-every",type=int,default=4)
    train(p.parse_args())

