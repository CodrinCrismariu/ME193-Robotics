"""Train and export a co-speech GRU on frozen, time-aligned features and native G1 latents."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SpeechActionHead(nn.Module):
    def __init__(self, features, hidden=128):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(features,64),nn.LayerNorm(64),nn.SiLU())
        self.gru=nn.GRU(128,hidden,batch_first=True)
        self.output=nn.Linear(hidden,64)
        self.register_buffer("center",torch.zeros(features))
        self.register_buffer("spread",torch.ones(features))
        self.register_buffer("mean",torch.zeros(64))
        self.register_buffer("scale",torch.ones(64))

    def forward(self,features,previous,state):
        projected=self.project(((features-self.center)/self.spread).clamp(-6,6))
        values,state=self.gru(torch.cat((projected,previous),dim=-1),state)
        return self.output(values),state


def intervals(features, ends, selected, window):
    starts=np.r_[0,ends[:-1]]
    groups=[[],[],[],[]]
    for a,b in zip(starts[selected],ends[selected]):
        if b-a<window+1:continue
        valid=np.arange(a+1,b-window+1,2)
        groups[0].extend(valid)
        active=(features[a:b,384]>.022)|(features[a:b,392]>.5)
        # Use transcript and energy for marking a sustained pause in captured speech.
        quiet=np.convolve((~active).astype(int),np.ones(6,dtype=int),'same')>=6
        switches=np.diff(np.r_[False,quiet,False].astype(int))
        for g,points in ((1,np.flatnonzero(switches==1)),(2,np.flatnonzero(switches==-1))):
            for point in points:
                start=np.clip(a+point-window//2,a+1,b-window)
                groups[g].append(start)
        if quiet.any():
            points=np.flatnonzero(quiet)[::8]
            groups[3].extend(np.clip(a+points-window//2,a+1,b-window))
    return [np.asarray(x if len(x) else groups[0],dtype=int) for x in groups]


def rollout(net,x,initial=None):
    state=x.new_zeros(1,len(x),128)
    prev=x.new_zeros(len(x),1,64) if initial is None else initial
    output=[]
    for t in range(x.shape[1]):
        prev,state=net(x[:,t:t+1],prev,state)
        output.append(prev)
    return torch.cat(output,1)


def run(data,output,steps,device):
    torch.manual_seed(193)
    torch.set_num_threads(3)
    rng=np.random.default_rng(193)
    z=np.load(data)
    features=z["features"].astype("f4")
    target=z["target"].astype("f4")
    ends=z["ends"]; split=z["train"]
    starts=np.r_[0,ends[:-1]]
    if set(s.split('_')[0] for s in z['ids'][split]) & set(s.split('_')[0] for s in z['ids'][~split]):
        raise ValueError("Train and validation speakers overlap")
    train_frame=np.repeat(split,np.diff(np.r_[0,ends]))
    X=torch.from_numpy(features).to(device);Y=torch.from_numpy(target).to(device)
    def init():
        net=SpeechActionHead(X.shape[1]).to(device)
        net.center.copy_(X[train_frame].mean(0));net.spread.copy_(X[train_frame].std(0).clamp_min(.012))
        net.mean.copy_(Y[train_frame].mean(0));net.scale.copy_(Y[train_frame].std(0).clamp_min(.055))
        return net
    net=init(); Z=(Y-net.mean)/net.scale
    output.parent.mkdir(exist_ok=True,parents=True)
    a=starts[np.flatnonzero(split)[0]]+35
    seq=X[a:a+36][None]
    truth=Z[a:a+36][None]
    # Prove alignment, autoregressive memory and quantizer units on one recorded gesture.
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for k in range(420):
        pred=rollout(net,seq)
        loss=F.mse_loss(pred,truth)
        opt.zero_grad();loss.backward();opt.step()
        if k%20==0 and loss.item()<.012:break
    sanity=float(((rollout(net,seq)-truth).abs()*net.scale).mean().detach()*16)
    print(json.dumps(dict(one_clip_mean_error_fsq_levels=sanity,steps=k+1)),flush=True)
    if sanity>1:raise RuntimeError("One-gesture replay exceeds one FSQ level")
    net=init(); opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.002)
    window=40; pools=intervals(features,ends,split,window)
    valstarts=np.concatenate([np.linspace(a+1,b-83,4,dtype=int) for a,b in zip(starts[~split],ends[~split]) if b-a>84])
    ix_val=torch.as_tensor(valstarts[:,None]+np.arange(80),device=device)
    best=float('inf'); history=[]
    params=sum(p.numel() for p in net.parameters())
    print(json.dumps(dict(parameters=params,train=int(split.sum()),heldout=int((~split).sum()),device=device)),flush=True)
    elapsed=time.monotonic()
    for step in range(1,steps+1):
        ii=np.concatenate([rng.choice(pool,n) for pool,n in zip(pools,(40,8,8,8))])
        ix=torch.as_tensor(ii[:,None]+np.arange(window),device=device)
        x=X[ix]; y=Z[ix]; past=Z[ix-1]
        h=x.new_zeros(1,len(x),128)
        # Two passes expose training to its own history without replaying a full
        # unrolled sequence for every minibatch. An actual rollout selects checkpoints.
        with torch.no_grad():
            prior,_=net(x,past*(torch.rand(len(x),1,1,device=device)>.55),h)
        drive=torch.cat((h.new_zeros(len(x),1,64),prior[:,:-1]),1)
        use_real=torch.rand(len(x),window,1,device=device)<.23
        pred,_=net(x,torch.where(use_real,past,drive.detach()),h)
        loss=F.smooth_l1_loss(pred,y)+.6*F.smooth_l1_loss(pred.diff(dim=1),y.diff(dim=1))
        if step%8==0:
            auto=rollout(net,x[:12,:18]);loss=loss+.65*F.smooth_l1_loss(auto,y[:12,:18])
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%200==0 or step==1 or step==steps:
            with torch.no_grad():
                pred=rollout(net,X[ix_val])
                err=float(((pred-Z[ix_val]).abs()*net.scale).mean()*16)
                motion=float(pred.diff(dim=1).square().mean().sqrt()/Z[ix_val].diff(dim=1).square().mean().sqrt())
            row=dict(step=step,levels=round(err,4),velocity_ratio=round(motion,3),seconds=round(time.monotonic()-elapsed,1))
            history.append(row);print(json.dumps(row),flush=True)
            score=err+.25*abs(1-motion)
            if step>=min(200,steps) and score<best:
                best=score
                torch.save(dict(weights={k:v.detach().cpu() for k,v in net.state_dict().items()},features=X.shape[1],parameters=params,step=step),output)
                net.to(device)
    report=dict(features="frozen MiniLM word states and causal speech features",training_clips=int(split.sum()),
                validation_ids=z["ids"][~split].tolist(),one_clip_mean_error_fsq_levels=sanity,
                parameters=params,history=history)
    output.with_suffix(".json").write_text(json.dumps(report,indent=2))


def export(checkpoint, out):
    d=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=SpeechActionHead(d['features'])
    model.load_state_dict(d['weights']);model.eval()
    class Step(nn.Module):
        def __init__(self,net):
            super().__init__();self.net=net
        def forward(self,features,previous,state):
            y,state=self.net(features,(previous-self.net.mean)/self.net.scale,state)
            return (y*self.net.scale+self.net.mean).clamp(-1,15/16),state
    wrapped=Step(model)
    torch.onnx.export(wrapped,(torch.zeros(1,1,d['features']),model.mean.reshape(1,1,64),
                      torch.zeros(1,1,128)),out,input_names=['features','previous','state'],
                      output_names=['code','next_state'],opset_version=17)
    np.save(Path(out).with_suffix('.initial.npy'),model.mean.numpy())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--data",type=Path)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--export",type=Path)
    ap.add_argument("--steps",type=int,default=3000);ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    if args.export:export(args.output,args.export)
    else:run(args.data,args.output,args.steps,args.device)

