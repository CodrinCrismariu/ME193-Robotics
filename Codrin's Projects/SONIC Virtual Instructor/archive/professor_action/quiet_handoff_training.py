"""Fit a CPU onset selector and export a bounded native quiet handoff."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from professor_action.quiet_brake_training import ort_session
from professor_action.quiet_handoff_rollouts import DELTA, DURATIONS, EARLY, MAX_END, SLEW, analytic
from sonic import REST


NAMES=("body","previous","velocity","proposal","quiet_age","available","handoff")
SELECTOR_INPUTS=("body","previous","velocity")


def handoff_features(body,previous,velocity,rest):
    q=body[:,:29]
    qd=body[:,29:58]
    gravity=body[:,58:61]
    imu=body[:,61:64]
    from_rest=previous-rest
    # Preserve mirrored equivalence by using bilateral velocity and angle magnitudes.
    rms=lambda x: (x.square().mean(1)+1e-8).sqrt()
    return torch.stack((rms(qd[:,:12]),rms(qd[:,12:15]),rms(qd[:,15:]),
                        qd[:,:12].abs().amax(1),rms(q[:,:12]),rms(q[:,12:15]),rms(q[:,15:]),
                        rms(gravity[:,:2]),rms(imu),imu.abs().amax(1),
                        rms(from_rest),from_rest.abs().amax(1),rms(velocity),
                        torch.maximum(rms(qd[:,15:22]),rms(qd[:,22:29])),
                        (qd[:,:6].abs().mean(1)-qd[:,6:12].abs().mean(1)).abs(),
                        (gravity[:,2]+1).abs()),dim=1)


class Selector(nn.Module):
    def __init__(self,rest,mean,scale,coef,bias,margin,force_fixed):
        super().__init__()
        self.register_buffer("rest",rest)
        self.register_buffer("mean",mean)
        self.register_buffer("scale",scale)
        self.register_buffer("coef",coef)
        self.register_buffer("bias",bias)
        self.register_buffer("choices",torch.tensor(DURATIONS,dtype=torch.float32))
        self.register_buffer("fixed",torch.tensor(float(force_fixed),dtype=torch.float32))
        self.register_buffer("margin",torch.tensor([0]+[margin]*(len(DURATIONS)-1),dtype=torch.float32))

    def forward(self,body,previous,velocity):
        x=handoff_features(body,previous,velocity,self.rest)
        safe=torch.isfinite(x).all(1,keepdim=True)
        x=torch.where(safe,((x-self.mean)/self.scale).clamp(-6,6),torch.zeros_like(x))
        cost=x@self.coef+self.bias+self.margin
        choice=self.choices[cost.argmin(1)][:,None]
        choice=torch.where(self.fixed>=0,self.fixed,choice)
        return torch.where(safe,choice,torch.zeros_like(choice))


class BoundedStop(nn.Module):
    def __init__(self,rest):
        super().__init__()
        self.register_buffer("rest",rest)

    def forward(self,body,previous,velocity,proposal,quiet_age,available,handoff):
        safe=torch.isfinite(body).all(1,keepdim=True)&torch.isfinite(velocity).all(1,keepdim=True)
        safe=safe&torch.isfinite(quiet_age)&torch.isfinite(handoff)&(available>.5)
        safe=safe&torch.isfinite(previous).all(1,keepdim=True)&torch.isfinite(proposal[:,0]).all(1,keepdim=True)
        previous=torch.where(safe,previous,self.rest)
        anchor=torch.where(safe,proposal[:,0],self.rest)
        seconds=torch.where(safe,handoff.clamp(0,1.44),torch.zeros_like(handoff))
        age=torch.where(safe,quiet_age.clamp(0,60),torch.zeros_like(quiet_age))
        output=[]
        for j in range(1,5):
            t=age+j*DELTA
            phase=((t-EARLY)/(seconds-EARLY).clamp_min(.08)).clamp(0,1)
            alpha=(1-phase.square()*(3-2*phase))*(seconds>0)
            desired=self.rest+alpha*(anchor-self.rest)-previous
            toward=self.rest-previous
            directed=desired.clamp(toward.clamp_max(0),toward.clamp_min(0))
            delta=torch.where((t>EARLY)|(seconds==0),directed,desired)
            previous=((previous+delta.clamp(-SLEW,SLEW)).clamp(-1,15/16)*16).round()/16
            output.append(previous)
        return torch.stack(output,dim=1)


def load(folder,name):
    with np.load(folder/f"select-{name}.npz",allow_pickle=False) as dataset:
        return tuple(torch.from_numpy(dataset[x]) for x in (*SELECTOR_INPUTS,"cost"))


def tune(fit,dev,rest,fixed):
    training=handoff_features(*fit[:3],rest)
    mean=training.mean(0)
    scale=training.std(0).clamp_min(.01)
    x=((training-mean)/scale).clamp(-6,6).double()
    dx=((handoff_features(*dev[:3],rest)-mean)/scale).clamp(-6,6).double()
    relative=(fit[3]-fit[3][:,:1]).double().clamp(-4,8)
    offset=relative.mean(0)
    best=None
    settings=[]
    fixed_idx=DURATIONS.index(fixed)
    target=dev[3]
    fixed_scores=target[:,fixed_idx]
    fixed_falls=int((fixed_scores>=60).sum())
    for strength in (2.,10.,40.,120.):
        coef=torch.linalg.solve(x.T@x+strength*torch.eye(x.shape[1],dtype=x.dtype),x.T@(relative-offset))
        for margin in (0.,.10,.25,.50,.85,1.2):
            cost=dx@coef+offset+torch.tensor([0]+[margin]*(len(DURATIONS)-1))
            choices=cost.argmin(1)
            actual=target.gather(1,choices[:,None]).flatten()
            score=float(actual.mean())
            falls=int((actual>=60).sum())
            row=dict(ridge=strength,margin=margin,score=score,falls=falls,
                     histogram=torch.bincount(choices,minlength=len(DURATIONS)).tolist())
            settings.append(row)
            if falls<=fixed_falls and score<float(fixed_scores.mean()) and (best is None or score<best[0]):
                best=score,row,coef
    if best is None:
        model=Selector(rest,mean,scale,torch.zeros((len(mean),len(DURATIONS))),
                       torch.zeros(len(DURATIONS)),0.,fixed)
        selected=dict(fixed_fallback=fixed,score=float(fixed_scores.mean()),falls=fixed_falls)
    else:
        _,selected,coef=best
        model=Selector(rest,mean,scale,coef.float(),offset.float(),selected["margin"],-1.)
    return model,selected,settings


def verify(stop,selector,rest,dev):
    runner=ort_session(stop)
    selector_ort=ort_session(selector)
    tolerances=[]
    checks=0
    rng=np.random.default_rng(193)
    fixed=rest.numpy()
    expected_shape=(1,1)
    for n in range(40):
        origin=rng.integers(-16,16,64).astype("f4")/16
        anchor=rng.integers(-16,16,64).astype("f4")/16
        body,previous,velocity=(x[n%len(x):n%len(x)+1].numpy() for x in dev[:3])
        run=selector_ort.run(["handoff"],dict(zip(SELECTOR_INPUTS,(body,previous,velocity))))[0]
        if run.shape!=expected_shape or min(abs(float(run[0,0])-d) for d in DURATIONS)>1e-6:
            raise ValueError("Selector returned an undeclared duration")
        for duration in (*DURATIONS,float(run[0,0])):
            prev=origin.copy()
            for frame in range(30):
                age=frame*.08
                p=dict(body=body,previous=prev[None],velocity=velocity,
                       proposal=np.repeat(anchor[None,None],4,1),quiet_age=np.array([[age]],dtype="f4"),
                       available=np.ones((1,1),dtype="f4"),handoff=np.array([[duration]],dtype="f4"))
                actual=runner.run(["frames"],p)[0][0]
                expected=analytic(prev,anchor,fixed,age,duration)
                error=float(np.max(np.abs(expected-actual)))
                tolerances.append(error)
                if error>1/16+1e-6:
                    raise ValueError("Reference differs from the analytic schedule")
                if not np.array_equal(actual*16,np.rint(actual*16)) or (np.abs(np.diff(
                        np.r_[prev[None],actual],axis=0))>SLEW).any():
                    raise ValueError("Non-native or abrupt control references")
                movement=np.abs(np.r_[prev[None],actual]-fixed)
                for j in range(1,5):
                    if (age+j*DELTA>EARLY+1e-6 or duration==0) and (movement[j]>movement[j-1]).any():
                        raise ValueError("The scheduled handoff moved away from REST")
                    if age+j*DELTA>=MAX_END-1e-6 and not np.array_equal(actual[j-1],fixed):
                        raise ValueError("The generated references failed the terminal bound")
                prev=actual[-1]
                checks+=1
    return checks,max(tolerances)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    torch.set_num_threads(2)
    config=json.loads((args.out/"protocol.json").read_text())
    fit,dev=load(args.out,"train"),load(args.out,"development")
    rest=torch.from_numpy(np.load(args.reference/"listening-rest.npy",allow_pickle=False))
    model,choice,grid=tune(fit,dev,rest,float(config["fixed_seconds"]))
    selector=args.out/"listening-handoff.onnx"
    stop=args.out/"listening-stop.onnx"
    export=dict(dynamo=False,opset_version=17)
    test=tuple(x[:1] for x in dev[:3])
    torch.onnx.export(model.eval(),test,str(selector),input_names=list(SELECTOR_INPUTS),
                      output_names=["handoff"],**export)
    body,previous,velocity=test
    matrices=(body,previous,velocity,rest[None,None].repeat(1,4,1),
              torch.zeros((1,1)),torch.ones((1,1)),torch.tensor([[float(config["fixed_seconds"])]],dtype=torch.float32))
    torch.onnx.export(BoundedStop(rest).eval(),matrices,str(stop),input_names=list(NAMES),
                      output_names=["frames"],**export)
    checks,diff=verify(stop,selector,rest,dev)
    for asset in ("listening-anchor.onnx","listening-rest.npy"):
        shutil.copy2(args.reference/asset,args.out/asset)
    for asset in ("listening-anchor.onnx","listening-rest.npy"):
        if sha(args.reference/asset)!=sha(args.out/asset):
            raise ValueError("Verified previous reference asset changed")
    metadata=dict(fixed_handoff_seconds=config["fixed_seconds"],selected=choice,dev_trials=grid,
                  train_cases=len(fit[0]),dev_cases=len(dev[0]),native_grid_cases=checks,
                  terminal_bound_seconds=MAX_END,analytic_max_difference=diff,
                  sha256={n:sha(args.out/n) for n in
                          ("listening-anchor.onnx","listening-rest.npy","listening-stop.onnx","listening-handoff.onnx")})
    target=args.out/"handoff-config.json"
    target.write_text(json.dumps(metadata,indent=2))
    print(json.dumps({k:v for k,v in metadata.items() if k!="dev_trials"},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    run(p.parse_args())

