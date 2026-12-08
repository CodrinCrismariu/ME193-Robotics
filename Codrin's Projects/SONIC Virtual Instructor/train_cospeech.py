"""Train speech-to-motion in continuous windows; hold out entire BEAT2 speakers."""
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from cospeech import SpeechMotion, WINDOW, colored_noise
from action_diffusion import noise_level

ROOT=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps",type=int,default=7200)
    ap.add_argument("--batch",type=int,default=64)
    args=ap.parse_args()
    dev="cuda"
    torch.manual_seed(193)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    net=SpeechMotion().to(dev)
    dataset=np.load(ROOT/"data/cospeech.npz")
    ends=dataset["ends"]
    begins=np.r_[0,ends[:-1]]
    split=dataset["train"]
    starts=[np.concatenate([np.arange(a,b-WINDOW,3) for a,b,in_train in zip(begins,ends,split) if in_train==which])
            for which in (True,False)]
    starts=[torch.from_numpy(a).to(dev) for a in starts]
    feats=torch.from_numpy(dataset["features"].astype(np.float32)).to(dev)
    truth=torch.from_numpy(dataset["target"].astype(np.float32)).to(dev)
    train_indices=np.concatenate([np.arange(a,b,4) for a,b,ok in zip(begins,ends,split) if ok])
    net.mean.copy_(truth[train_indices].mean(0))
    net.scale.copy_(truth[train_indices].std(0).clamp_min(.035))
    net.fmean.copy_(feats[train_indices].mean(0))
    net.fscale.copy_(feats[train_indices].std(0).clamp_min(.012))
    norm=(truth-net.mean[0])/net.scale[0]
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.01,fused=True)
    generator=torch.Generator(device=dev).manual_seed(193)
    best=float("inf")
    offsets=torch.arange(WINDOW,device=dev)
    started=time.monotonic()

    def loss_for(pool,rng,train):
        index=pool[torch.randint(len(pool),(args.batch,),generator=rng,device=dev),None]+offsets
        y=norm[index]
        feats_win=feats[index]
        t=.001+.997*torch.rand(args.batch,device=dev,generator=rng)
        c,s=noise_level(t)
        noise=colored_noise(y.shape,dev,rng)
        noisy=c*y+s*noise
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            cond=net.condition(feats_win)
            if train:
                drop=torch.rand((args.batch,1,1),device=dev,generator=rng)<.12
                cond=cond.masked_fill(drop,0)
            pred=net.velocity(noisy,t,cond).float()
        v=c*noise-s*y
        mse=(pred-v).square()
        clean=c*noisy-s*pred
        # Joint channels and trajectory velocities directly supervise visible motion.
        return mse[:,:,:64].mean()+.65*mse[:,:,64:].mean()+.20*F.l1_loss(torch.diff(clean,dim=1),torch.diff(y,dim=1))

    print(json.dumps(dict(job=os.environ["SLURM_JOB_ID"],device=torch.cuda.get_device_name(),
               parameters=sum(p.numel() for p in net.parameters()),windows=[len(v) for v in starts])),flush=True)
    for step in range(1,args.steps+1):
        net.train()
        ratio=max(0,(step-200)/max(1,args.steps-200))
        opt.param_groups[0]["lr"]=.0004*min(step/200,1)*(.15+.85*(1+math.cos(math.pi*ratio))/2)
        loss=loss_for(starts[0],generator,True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step==1 or step%200==0 or step==args.steps:
            net.eval()
            rng=torch.Generator(device=dev).manual_seed(819)
            with torch.no_grad():
                v=np.mean([loss_for(starts[1],rng,False).item() for _ in range(6)])
            print(json.dumps(dict(step=step,train=round(loss.item(),4),val=round(v,4),
                                  sec=round(time.monotonic()-started))),flush=True)
            if v<best:
                best=v
                path=ROOT/"checkpoints/cospeech.pt"
                torch.save(dict(config=net.config,model=net.state_dict(),step=step,val=float(v),
                                job=os.environ["SLURM_JOB_ID"]),path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()

