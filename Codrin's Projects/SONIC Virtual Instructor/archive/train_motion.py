"""Fit the text-conditional SONIC latent diffusion network on one allocated GPU."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from action_diffusion import ActionDiffusion, noise_level

ROOT=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps",type=int,default=2600)
    ap.add_argument("--batch",type=int,default=64)
    ap.add_argument("--cpu",action="store_true")
    opt=ap.parse_args()
    device="cpu" if opt.cpu else "cuda"
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("No allocated GPU detected.")
    torch.manual_seed(193)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    dataset=np.load(ROOT/"data/motion.npz")
    # All retimings and mirrored examples with a shared source ID stay together.
    sources=dataset["source_ids"]
    unique=np.unique(sources)
    holdout=np.random.default_rng(193).permutation(unique)[:max(1,len(unique)//8)]
    valmask=np.isin(sources,holdout)
    train=torch.from_numpy(np.flatnonzero(~valmask)).to(device)
    val=torch.from_numpy(np.flatnonzero(valmask)).to(device)
    tokens=torch.from_numpy(dataset["tokens"].astype(np.float32)).to(device)
    labels=torch.from_numpy(dataset["labels"]).long().to(device)
    texts=torch.from_numpy(dataset["text"]).long().to(device)
    net=ActionDiffusion().to(device)
    net.mean.copy_(tokens[train].mean((0,1),keepdim=True))
    net.scale.copy_(tokens[train].std((0,1),keepdim=True).clamp_min(.10))
    normalized=(tokens-net.mean)/net.scale
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.01,fused=device=="cuda")
    train_rng=torch.Generator(device=device).manual_seed(193)
    best=float("inf")
    start=time.monotonic()
    job=os.getenv("SLURM_JOB_ID","")
    print(json.dumps(dict(job=job,device=torch.cuda.get_device_name() if device=="cuda" else device,
          parameters=sum(p.numel() for p in net.parameters()),training=len(train),validation=len(val),
          distinct_source_ids=len(unique))),flush=True)

    def loss_for(split,generator):
        def uniform(*shape):
            return torch.rand(shape,device=device,generator=generator)
        index=split[torch.randint(len(split),(opt.batch,),device=device,generator=generator)]
        variation=torch.randint(texts.size(1),(opt.batch,),device=device,generator=generator)
        sentences=texts[labels[index],variation]
        clean=normalized[index]
        t=uniform(opt.batch)
        t=torch.where(uniform(opt.batch)<.24,.90+.098*t,t)
        c,s=noise_level(t)
        noise=torch.randn(clean.shape,device=device,generator=generator)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
            pred=net.denoise(c*clean+s*noise,t,net.condition(sentences))
        pred=pred.float()
        loss=F.mse_loss(pred,clean)+.20*F.mse_loss(torch.diff(pred,dim=1),torch.diff(clean,dim=1))
        return loss

    for step in range(1,opt.steps+1):
        portion=max(0,(step-100)/max(1,opt.steps-100))
        optimizer.param_groups[0]["lr"]=.00065*min(1,step/100)*(.12+.88*(1+math.cos(math.pi*portion))/2)
        net.train()
        loss=loss_for(train,train_rng)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step==1 or step%100==0 or step==opt.steps:
            net.eval()
            val_rng=torch.Generator(device=device).manual_seed(5193)
            with torch.no_grad():
                value=float(np.mean([loss_for(val,val_rng).item() for _ in range(5)]))
            print(json.dumps(dict(step=step,train=round(loss.item(),5),val=round(value,5),
                             seconds=round(time.monotonic()-start))),flush=True)
            if value<best:
                best=value
                out=ROOT/"checkpoints/motion.pt"
                out.parent.mkdir(exist_ok=True)
                torch.save(dict(model=net.state_dict(),config=net.config,step=step,val=value,job=job),
                           out.with_suffix(".tmp"))
                out.with_suffix(".tmp").replace(out)


if __name__=="__main__":
    main()

