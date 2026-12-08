"""Learn a 50 Hz SONIC continuation from current joint angles, velocity, IMU and a proposed motion."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class StateDecoder(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean",torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer("scale",torch.as_tensor(scale,dtype=torch.float32))
        self.body=nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Linear(96,80),nn.SiLU())
        self.inverse=nn.Linear(80,64)
        self.control=nn.Sequential(nn.Linear(80+64+64+256+1,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU())
        self.gate=nn.Linear(192,256)
        self.residual=nn.Linear(192,256)
        nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)

    def forward(self,body,previous,velocity,proposal,quiet,available):
        encoded=self.body(((body-self.mean)/self.scale).clamp(-8,8))
        estimated=self.inverse(encoded)
        anchor=available*previous+(1-available)*estimated
        intent=proposal-anchor[:,None]
        hidden=self.control(torch.cat((encoded,anchor,velocity*available,intent.flatten(1),quiet),-1))
        action=anchor[:,None]+self.gate(hidden).sigmoid().reshape(-1,4,64)*intent+self.residual(hidden).reshape(-1,4,64)
        return action.clamp(-1,15/16),estimated


def source(folder):
    groups=[[],[]];clip_counts=[{},{}]
    for tag in ("beat50","kimodo-validated"):
        for idx,f in enumerate(sorted(folder.glob(tag+"-*.npz"))):
            with np.load(f) as d:
                held=int(str(d["split"])=="val" or (tag=="kimodo-validated" and idx%4==3))
                raw=d["fsq"].astype("f4")/16
                for seg in np.unique(d["segment"]):
                    mask=d["segment"]==seg
                    if mask.sum()<14:continue
                    groups[held].append((raw[mask],d["body"][mask],d["quiet"][mask]))
                clip_counts[held][tag]=clip_counts[held].get(tag,0)+1
    def pack(seqs):
        raw=np.concatenate([s[0] for s in seqs]);body=np.concatenate([s[1] for s in seqs]).astype("f4")
        quiet=np.concatenate([s[2] for s in seqs])
        starts=np.r_[0,np.cumsum([len(x[0]) for x in seqs])]
        indices=np.concatenate([np.arange(a+2,b-7) for a,b in zip(starts,starts[1:])])
        return tuple(torch.from_numpy(x) for x in (raw,body,quiet,indices))
    return [pack(s) for s in groups],clip_counts


def run(a):
    torch.manual_seed(1939);torch.set_num_threads(a.threads)
    (train,val),counts=source(a.data)
    raw,body,quiet,ix=train
    usable=ix[quiet[ix]]
    if len(usable)<200:raise ValueError("Too few measured listening blocks")
    # A listening destination is a real low-speed capture nearest the quiet training median.
    low=usable[body[usable,29:58].norm(dim=1)<=body[usable,29:58].norm(dim=1).quantile(.25)]
    center=raw[low].mean(0)
    target=raw[low[(raw[low]-center).square().mean((1,2)).argmin()]].clone()
    m=StateDecoder(body[ix].mean(0),body[ix].std(0).clamp_min(.04))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0005)
    def draws(data,n,training):
        raw,body,q,ix=data
        idx=ix[torch.randint(len(ix),(n,))]
        if training:
            silent=ix[q[ix]]
            idx[:n//5]=silent[torch.randint(len(silent),(n//5,))]
        delta=torch.randint(0,7,(n,))
        clean=torch.rand(n)<(a.clean_fraction if training else .30)
        delta[clean]=0
        proposal=raw[idx+delta].clone()
        idle=q[idx,None] & (torch.rand(n,1)<.65)
        proposal=torch.where(idle[:,:,None],target,proposal)
        if training:
            noisy=(~clean[:,None,None] if a.native_grid else 1.)
            proposal=(proposal+noisy*torch.randn_like(proposal)*.025).clamp(-1,15/16)
        prior=raw[idx-1,-1];v=prior-raw[idx-1,-2]
        valid=(torch.rand(n,1)>.32).float() if training else torch.ones(n,1)
        return [body[idx],prior,v,proposal,idle.float(),valid],raw[idx]
    for k in range(1,a.steps+1):
        data,expected=draws(train,a.batch,True)
        pred,estimate=m(*data)
        if a.native_grid:
            # The controller accepts only multiples of 1/16. Backpropagate through
            # the exact grid used in free-running playback, including one-bin changes.
            grid=(pred*16).round()/16
            pred=pred+(grid-pred).detach()
        prev=data[1][:,None]
        vel=torch.cat((prev,pred),1).diff(dim=1);ref=torch.cat((prev,expected),1).diff(dim=1)
        loss=F.smooth_l1_loss(pred,expected,beta=.06)+.42*F.smooth_l1_loss(vel,ref,beta=.035)+.15*F.smooth_l1_loss(estimate,prev[:,0],beta=.08)
        if a.native_grid:
            # Native one-bin movements from speech are rare among the stationary axes.
            # Measure their loss separately so predicting rest everywhere cannot dominate.
            active=(expected-prev).abs()>.03
            motion=F.smooth_l1_loss(pred,expected,beta=.035,reduction="none")
            loss=loss+.30*(motion*active).sum()/active.sum().clamp_min(1)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if k%500==0: print(k,round(loss.item(),5),flush=True)
        if k in (a.steps*2//3,a.steps*5//6):
            for g in opt.param_groups:g["lr"]*=.4
    m.eval()
    scores={}
    with torch.no_grad():
        data,expected=draws(val,4096,False)
        for label,features in [("measured",data),("body_shuffled",[data[0].roll(511,0),*data[1:]])]:
            out=m(*features)[0]
            scores[label]=float((out-expected).abs().mean())
        scores["unconditioned_proposal"]=float((data[3]-expected).abs().mean())
        scoring=[x[:1] for x in data]
    a.out.mkdir(parents=True,exist_ok=True)
    torch.save(m.state_dict(),a.out/"state-decoder.pt")
    torch.onnx.export(m,tuple(scoring),str(a.out/"state-decoder.onnx"),opset_version=17,
        input_names=["body","previous","velocity","proposal","quiet","available"],output_names=["frames","estimated_previous"])
    np.save(a.out/"listening.npy",target.numpy())
    info=dict(train_clips=counts[0],heldout_clips=counts[1],train_blocks=len(ix),quiet_blocks=len(usable),validation_blocks=len(val[-1]),
              trained_parameters=sum(x.numel() for x in m.parameters()),steps=a.steps,native_grid=a.native_grid,clean_fraction=a.clean_fraction,heldout_reference_mae=scores)
    (a.out/"training.json").write_text(json.dumps(info,indent=2));print(info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=4200);p.add_argument("--batch",type=int,default=160);p.add_argument("--threads",type=int,default=3)
    p.add_argument("--native-grid",action="store_true");p.add_argument("--clean-fraction",type=float,default=.30)
    run(p.parse_args())

