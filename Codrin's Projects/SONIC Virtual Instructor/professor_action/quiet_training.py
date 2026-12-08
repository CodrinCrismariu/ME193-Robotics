"""Fit a small measured-state native-token stopping adapter to stable closed-loop transitions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort


NAMES=("body","previous","velocity","proposal","quiet_age","available")
BASE_RATE=(.125,.0625)
FPS_GRID=16.


class ListeningStop(nn.Module):
    def __init__(self,mean,scale):
        super().__init__()
        self.register_buffer("mean",mean)
        self.register_buffer("scale",scale)
        self.register_buffer("ticks",torch.arange(1,5,dtype=torch.float32).reshape(1,4,1))
        self.body=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.net=nn.Sequential(nn.Linear(32+64+64+1,96),nn.SiLU(),
                               nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias,-2.6)

    def forward(self,body,previous,velocity,proposal,quiet_age,available):
        goal=proposal[:,0]
        delta=(goal-previous)*available
        carry=(goal-delta)[:,None]
        physical=self.body(((body-self.mean)/self.scale).clamp(-7,7))
        x=torch.cat((physical,delta,velocity*available,quiet_age.clamp(0,3)),dim=-1)
        # A per-block learned native-bin slew rate can settle immediately or over several ticks.
        # The generated path is monotonic toward REST and cannot move once it arrives.
        rate=.055+1.9*torch.sigmoid(self.net(x))
        distance=self.ticks*rate[:,None,:]
        step=delta[:,None,:].clamp(-distance,distance)
        action=(carry+step).clamp(-1,15/16)
        native=(action*FPS_GRID).round()/FPS_GRID
        if self.training:
            return action+(native-action).detach()
        return native


def load(folder,split,device):
    with np.load(folder/("transitions-"+split+".npz"),allow_pickle=False) as data:
        payload=tuple(torch.as_tensor(data[name],device=device,dtype=torch.float32) for name in (*NAMES,"target"))
    if not all(torch.isfinite(x).all() for x in payload):
        raise ValueError("Nonfinite transition data")
    return payload


def projection(inputs,rate):
    _,previous,_,proposal,_,available=inputs
    delta=(proposal[:,0]-previous)*available
    steps=torch.arange(1,5,dtype=previous.dtype,device=previous.device)[None,:,None]*rate
    return ((proposal[:,0]-delta)[:,None]+delta[:,None].clamp(-steps,steps)).mul(16).round().div(16)


def loss(prediction,target,previous):
    disagreement=(target-previous[:,None]).abs()
    informative=(disagreement>.01).float()
    error=(prediction-target).abs()
    base=F.smooth_l1_loss(prediction,target,beta=.06)
    motion=(error*informative).sum()/informative.sum().clamp_min(1)
    velocity=prediction.diff(dim=1,prepend=previous[:,None])
    measured=target.diff(dim=1,prepend=previous[:,None])
    return base+.42*motion+.20*F.smooth_l1_loss(velocity,measured,beta=.06)


@torch.inference_mode()
def summarize(data,net):
    inputs,target=data[:-1],data[-1]
    choices=dict(native_hold=inputs[3],native_fade=projection(inputs,BASE_RATE[0]),
                 native_slow_fade=projection(inputs,BASE_RATE[1]),candidate=net(*inputs))
    output={}
    informed=(target-inputs[1][:,None]).abs()>.01
    for key,prediction in choices.items():
        error=(prediction-target).abs()
        output[key]=dict(native_mae=float(error.mean()),
                         moving_native_mae=float(error[informed].mean()),
                         objective=float(loss(prediction,target,inputs[1])))
    return output


def run(args):
    torch.manual_seed(873)
    torch.set_num_threads(3)
    device=torch.device(args.device)
    train,dev=(load(args.folder,which,device) for which in ("train","development"))
    body=train[0]
    model=ListeningStop(body.mean(0),body.std(0).clamp_min(.04)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.008)
    # Prioritize active stopping blocks and keep quiet plateaus in each batch.
    previous,proposal=train[1],train[3]
    moving=torch.nonzero((previous-proposal[:,0]).abs().amax(1)>.01,as_tuple=True)[0]
    if len(moving)<50:
        raise ValueError("Too few moving quiet transitions")
    best=None
    progress={}
    for step in range(1,args.steps+1):
        model.train()
        selected=torch.randint(len(train[-1]),(64,),device=device)
        extra=moving[torch.randint(len(moving),(64,),device=device)]
        idx=torch.cat((selected,extra))
        batch=[x[idx] for x in train]
        prediction=model(*batch[:-1])
        error=loss(prediction,batch[-1],batch[1])
        opt.zero_grad()
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (200,400,700,1000,args.steps):
            model.eval()
            metrics=summarize(dev,model)
            value=metrics["candidate"]["objective"]
            progress[str(step)]=metrics
            print("Dev",step,metrics,flush=True)
            if best is None or value<best[0]:
                best=(value,step,{n:v.detach().cpu().clone() for n,v in model.state_dict().items()})
        if step==args.steps//2:
            for group in opt.param_groups:
                group["lr"]*=.4
    _,step,state=best
    model=model.cpu().eval()
    model.load_state_dict(state)
    path=args.folder/"listening-stop.onnx"
    temporary=args.folder/"listening-stop.part.onnx"
    torch.save(model.state_dict(),args.folder/"listening-stop.pt")
    batched=[x[:32].cpu() for x in dev[:-1]]
    torch.onnx.export(model,tuple(x[:1] for x in batched),str(temporary),dynamo=False,opset_version=17,
                      input_names=list(NAMES),output_names=["frames"])
    onnx=ort.InferenceSession(str(temporary),providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        truth=model(*batched).numpy()
    raw=np.concatenate([onnx.run(["frames"],dict(zip(NAMES,(x[i:i+1].numpy() for x in batched))))[0]
                        for i in range(len(truth))])
    error=float(np.abs(truth-raw).max())
    if error>0 or not np.array_equal(raw*16,np.rint(raw*16)):
        raise ValueError(f"Expected exact native ONNX parity, got {error}")
    # Verify no-state and already-settled fallback leave every native tick untouched.
    for no_state in (True,False):
        trial={n:x[:1].numpy().copy() for n,x in zip(NAMES,batched)}
        if no_state:
            trial["available"].fill(0)
        else:
            trial["previous"]=trial["proposal"][:,0].copy()
        work=onnx.run(["frames"],trial)[0]
        if not np.array_equal(work,trial["proposal"]):
            raise ValueError("Quiescent fallback changed the native rest packet")
    temporary.replace(path)
    result=dict(steps=args.steps,chosen_step=step,parameters=sum(t.numel() for t in model.parameters()),
                train_packets=len(train[-1]),train_moving_packets=len(moving),development_packets=len(dev[-1]),
                development_scores=progress,onnx_max_native_difference=error,steady_native_fallback=True,
                onnx_bytes=path.stat().st_size,onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.folder/"training.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="development_scores"},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",required=True,type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--steps",type=int,default=1400)
    run(parser.parse_args())

