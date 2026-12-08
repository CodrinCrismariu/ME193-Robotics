"""Train the bounded-context co-speech policy on the prepared, split BEAT2 retargets."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from motion.block_motion import BLOCK, PAST, BlockMotion

ROOT=Path(__file__).resolve().parents[1]


def windows(data):
    features=data["features"]
    # Require both the aligned transcript and recorded audio to indicate quiet.
    quiet=(features[:,392]<.5)&(features[:,384]<.02)
    groups=[{k:[] for k in ("all","ending","quiet","resuming","terminal")} for _ in range(2)]
    terminal=np.zeros(len(features),dtype="f4")
    for start,end,train_clip in zip(np.r_[0,data["ends"][:-1]],data["ends"],data["train"]):
        group=groups[0 if train_clip else 1]
        good=np.arange(start+PAST,end-BLOCK+1)
        group["all"].extend(good[::2])
        local=quiet[start:end]
        changes=np.diff(np.r_[False,local,False].astype("i1"))
        for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            if b-a<6:continue
            if a>=4 and (~local[a-4:a]).sum()>=3:
                group["ending"].extend(start+np.arange(max(PAST,a-3),min(len(local)-BLOCK+1,a+6)))
                if b==len(local):
                    terminal[start+a:end]=1.
                    group["terminal"].extend(start+np.arange(max(PAST,a-3),b-BLOCK+1))
            if b+4<=len(local) and (~local[b:b+4]).sum()>=3:
                group["resuming"].extend(start+np.arange(max(PAST,b-3),min(len(local)-BLOCK+1,b+5)))
            group["quiet"].extend(start+np.arange(max(PAST,a+4),min(len(local)-BLOCK+1,b-BLOCK+1),2))
    return [{k:np.unique(v).astype("i8") for k,v in g.items()} for g in groups],terminal


def train(args):
    torch.manual_seed(193)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev=torch.device(args.device)
    data=np.load(args.dataset,allow_pickle=False)
    split=data['train']
    groups,terminal=windows(data)
    x=torch.as_tensor(np.column_stack((data['features'].astype('f4'),terminal)),device=dev)
    raw=torch.as_tensor(data['target'].astype('f4'),device=dev)
    pools=[{k:torch.as_tensor(v,device=dev) for k,v in group.items()} for group in groups]
    net=BlockMotion(channels=raw.shape[1]).to(dev)
    reference=pools[0]["all"][::3]
    net.mean.copy_(raw[reference].mean(0));net.scale.copy_(raw[reference].std(0).clamp_min(.035))
    net.fmean.copy_(x[reference].mean(0));net.fscale.copy_(x[reference].std(0).clamp_min(.012))
    y=(raw-net.mean)/net.scale
    context=torch.arange(-PAST,BLOCK,device=dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.008)
    best=float('inf')
    params=sum(p.numel() for p in net.parameters())
    print(json.dumps(dict(parameters=params,windows=[{k:len(v) for k,v in g.items()} for g in pools],source_frames=len(raw),job=os.getenv('SLURM_JOB_ID'),
                          device=str(dev))),flush=True)
    def loss(pool,rng,augment):
        counts=[int(.45*args.batch),int(.17*args.batch),int(.12*args.batch),int(.15*args.batch)]
        counts.append(args.batch-sum(counts))
        mid=torch.cat([p[torch.randint(len(p),(n,),device=dev,generator=rng)] for p,n in zip(pool.values(),counts)])
        ix=mid[:,None]+context
        feats=x[ix].clone();hist=y[ix[:,:PAST]].clone();target=y[ix[:,PAST:]]
        voiced=((feats[:,PAST:,392]>.5)|(feats[:,PAST:,384]>=.02)).float()[:,:,None]
        if augment:
            # The streaming encoder only knows a committed text prefix and an estimated word clock.
            # Shift the semantic alignment modestly and occasionally train from acoustics alone.
            shift=torch.randint(-2,3,(len(mid),1),generator=rng,device=dev)
            local=(torch.arange(PAST+BLOCK,device=dev)+shift).clamp(0,PAST+BLOCK-1)
            feats[:,:,:384]=feats[torch.arange(len(mid),device=dev)[:,None],local,:384]
            feats[:,:,:384]*=(torch.rand((len(mid),1,1),device=dev,generator=rng)>.18)
            quiet=(feats[:,:,392]<.5)&(feats[:,:,384]<.02)
            # After an utterance the input can be digitally silent, with no next word.
            # Retain the measured motion targets from those same quiet frames.
            blank=quiet & (torch.rand((len(mid),1),device=dev,generator=rng)<.6)
            feats[:,:,:394]=feats[:,:,:394].masked_fill(blank[:,:,None],0.)
            hist+=.12*torch.randn(hist.shape,device=dev,generator=rng)
            cold=torch.rand((len(mid),1,1),device=dev,generator=rng)<.15
            hist=torch.where(cold,torch.zeros_like(hist),hist)
        t=.008+.984*torch.rand(len(mid),device=dev,generator=rng)
        theta=(t+.008)/1.008*math.pi/2
        c,s=theta.cos()[:,None,None],theta.sin()[:,None,None]
        # The same innovation distribution is used during inference.
        noise=torch.randn(target.shape,device=dev,generator=rng)
        noisy=c*target+s*noise
        condition,continuation,activity=net.heads(feats,hist)
        v=net(noisy,t,condition)
        clean=c*noisy-s*v
        target_speed=target[:,1:]-target[:,:-1]
        cont_error=F.smooth_l1_loss(continuation,target,reduction="none")
        return (F.mse_loss(v,c*noise-s*target)+.22*F.smooth_l1_loss(clean[:,1:]-clean[:,:-1],target_speed)
                +(cont_error*(1.4-.7*voiced)).mean()+.24*F.smooth_l1_loss(continuation[:,1:]-continuation[:,:-1],target_speed)
                +.20*F.binary_cross_entropy(activity,voiced))
    train_rng=torch.Generator(device=dev).manual_seed(193)
    started=time.monotonic()
    for step in range(1,args.steps+1):
        net.train()
        opt.param_groups[0]['lr']=.0007*min(step/100,1)*(.17+.83*(1+math.cos(math.pi*step/args.steps))/2)
        err=loss(pools[0],train_rng,True);opt.zero_grad(set_to_none=True);err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step==1 or step%250==0 or step==args.steps:
            net.eval()
            vrng=torch.Generator(device=dev).manual_seed(819)
            with torch.no_grad():val=float(torch.stack([loss(pools[1],vrng,False) for _ in range(8)]).mean())
            print(json.dumps(dict(step=step,training=round(float(err.detach()),4),validation=round(val,4),
                                  seconds=round(time.monotonic()-started,1))),flush=True)
            if val<best:
                best=val
                args.output.parent.mkdir(parents=True,exist_ok=True)
                tmp=args.output.with_suffix('.tmp')
                torch.save(dict(weights=net.state_dict(),width=net.width,channels=net.channels,step=step,validation=val,parameters=params,
                                job=os.getenv('SLURM_JOB_ID'),split_clips=[int(split.sum()),int((~split).sum())]),tmp)
                tmp.replace(args.output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/cospeech.npz')
    parser.add_argument('--output',type=Path,default=ROOT/'checkpoints/block-motion.pt')
    parser.add_argument('--steps',type=int,default=8000)
    parser.add_argument('--batch',type=int,default=192)
    parser.add_argument('--device',default='cuda')
    train(parser.parse_args())

