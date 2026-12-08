"""Train a reach residual with a finite-limit 50 Hz first-step constraint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from head_display.reach_curve import ReachCurve, basis
from professor_action.train_reach_curve import trajectories
from professor_action.train_reach_prior import ResidualFit, partition, sample, sha, group

TEST_SEED = 20261217
NAME = ("interior_mae_rad","initial_velocity_mae_rad_s","terminal_velocity_mae_rad_s")
STILL_MAX = .02


class RuntimeFit(ResidualFit):
    def __init__(self, fit, device, limits):
        super().__init__(fit,device)
        self.limits = limits.astype("f4")
        self.low,self.high = self.tensor(self.limits.T)
        self.phases50 = self.tensor(basis(np.linspace(0,1,19)))

    def error(self, batch, network=None, gain=1., constrained=True):
        target, measured, duration, first, last, dt = batch
        velocity = measured.clone()
        velocity[:,1] = 0
        controls, features = self.controls(target,velocity,duration)
        offset = None
        if network is not None:
            offset = network(features).reshape(-1,4,29)*gain
            controls[:,2:6] = controls[:,2:6]+offset
        requested = target[:,0]+dt[:,None]*measured[:,0]
        feasible = requested.clamp(self.low,self.high)
        if constrained:
            support = first[:,2:6]
            direction = support/support.square().sum(1,keepdim=True)
            difference = feasible-(first[:,None]@controls).squeeze(1)
            controls[:,2:6] = controls[:,2:6]+direction[:,:,None]*difference[:,None]
        path = (self.phases50@controls).clamp(self.low,self.high)
        first_pose = (first[:,None]@controls).squeeze(1).clamp(self.low,self.high)
        penultimate = (last[:,None]@controls).squeeze(1).clamp(self.low,self.high)
        interior = (path-target)[:,1:-1].abs().mean((1,2))
        step = (first_pose-requested).abs().mean(1)/dt
        end = (target[:,-1].clamp(self.low,self.high)-penultimate).abs().mean(1)/dt
        return torch.stack((interior,step,end),dim=1),offset,controls

    @torch.inference_mode()
    def metric(self,batch,network=None,gain=1.,constrained=True):
        return self.error(batch,network,gain,constrained)[0].cpu().numpy()

    def save(self, network, gain, dest):
        self.export(network,gain,dest)
        with np.load(dest,allow_pickle=False) as source:
            weights = dict(source)
        np.savez_compressed(dest, **weights, curve_version=3, joint_limits=self.limits)


def metric_map(values):
    if not len(values):
        return dict(windows=0)
    return dict(windows=len(values),**dict(zip(NAME,values.mean(0).astype(float))))


def tune(fitter, train, development, steps):
    neural = (117,128,128,116)
    raw = fitter.metric(development,constrained=False)
    constrained = fitter.metric(development)
    record = dict(endpoint=metric_map(raw),constrained_endpoint=metric_map(constrained),trials=[])
    best = None
    for shrinkage in (.01,.05):
        torch.manual_seed(193)
        model = nn.Sequential(nn.Linear(neural[0],neural[1]),nn.SiLU(),
                              nn.Linear(neural[1],neural[2]),nn.SiLU(),
                              nn.Linear(neural[2],neural[3])).to(fitter.device)
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.01)
        for step in range(1,steps+1):
            idx = torch.randint(len(train[0]),(128,),device=fitter.device)
            values,offset,_ = fitter.error(tuple(x[idx] for x in train),model)
            loss = values[:,0].mean()+shrinkage*offset.abs().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step()
            if step in (steps//8,steps//4,steps//2,steps):
                for gain in (.25,.5,.75,1.):
                    stats = metric_map(fitter.metric(development,model,gain))
                    trial = dict(step=step,gain=gain,shrinkage=shrinkage,metrics=stats)
                    record["trials"].append(trial)
                    mae = stats[NAME[0]]
                    if mae < constrained[:,0].mean() and (best is None or mae < best[0]):
                        best = (mae,trial,{k:v.detach().clone() for k,v in model.state_dict().items()})
            if step == steps//2:
                for param in optimizer.param_groups:
                    param["lr"] *= .4
    if best is None:
        record["choice"] = dict(gain=0.,reason="No dev residual beat the constrained endpoint.")
        return model,0.,record
    _,record["choice"],state = best
    model.load_state_dict(state)
    return model,record["choice"]["gain"],record


def runtime_scores(curve, samples, limits):
    """Score actual NumPy baseline inference, using the same observed velocity and clipped output."""
    poses,velocity,duration = samples
    result = []
    for q,v,t in zip(poses,velocity[:,0],duration,strict=True):
        value = curve(q[0],q[-1],float(t),start_velocity=v,hz=50)
        value = value.clip(*limits.T)
        phased = curve(q[0],q[-1],float(t),start_velocity=v,hz=18/float(t)).clip(*limits.T)
        dt = float(t)/(len(value)-1)
        result.append(((np.abs(phased-q)[1:-1]).mean(),np.abs((value[1]-q[0])/dt-v).mean(),
                       np.abs(value[-1]-value[-2]).mean()/dt))
    return np.asarray(result)


def evaluate(fitter, model, gain, samples, indices, names, args):
    batch = fitter.pack(samples)
    output = {
        "endpoint": fitter.metric(batch,constrained=False),
        "constrained_endpoint": fitter.metric(batch),
        "v1": runtime_scores(ReachCurve(args.baseline/"reach-curve.npz"),samples,fitter.limits),
        "v3": fitter.metric(batch,model,gain)
    }
    # v3 uses the same 50 Hz constraint even when requesting 19 display/evaluation samples.
    exported = ReachCurve(args.out/"reach-curve.npz")
    np_values = runtime_scores(exported,samples,fitter.limits)
    parity = np.abs(np_values-output["v3"]).max(axis=0)
    if (parity > [1e-5,3e-5,3e-5]).any():
        raise ValueError(f"Export metric mismatch: {parity}")
    output["v3"] = np_values
    joint_velocity = samples[1][:,0]
    still = np.sqrt(np.mean(joint_velocity**2,axis=1)) <= STILL_MAX
    domain = np.array([track.split("/")[0] for track in names])[indices]
    ranges = {"all": np.ones(len(still),dtype=bool),"effectively_still":still,"moving":~still,
              "BEAT2":domain=="BEAT2","Kimodo":domain=="Kimodo"}
    changes = output["v3"]-output["endpoint"]
    aggregated = {split: {key:metric_map(value[each]) for key,value in output.items()}
                  for split,each in ranges.items()}
    per_track = [{"track":name,"group":group(name),"v3_minus_endpoint":metric_map(changes[indices==i]),
                  **{key:metric_map(value[indices==i]) for key,value in output.items()}}
                 for i,name in enumerate(names)]
    verified = []
    for q,v,t in zip(samples[0][::20],joint_velocity[::20],samples[2][::20],strict=True):
        pred=exported(q[0],q[-1],float(t),start_velocity=v)
        dt=float(t)/(len(pred)-1)
        requested=(q[0]+v*dt).clip(*fitter.limits.T)
        if not np.isfinite(pred).all() or (pred < fitter.limits[:,0]).any() or (pred > fitter.limits[:,1]).any():
            raise ValueError("Export produced infeasible samples.")
        verified.append(float(np.abs(pred[1]-requested).max()))
        if not np.array_equal(pred[[0,-1]],q[[0,-1]].clip(*fitter.limits.T)):
            raise ValueError("Endpoint changed unexpectedly.")
    if max(verified)>2e-6:
        raise ValueError(f"First-step projection drifted by {max(verified)} rad.")
    return aggregated,per_track,parity.tolist(),max(verified)


def run(args):
    if not args.evaluate_existing:
        args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3)
    clips,names=trajectories(args.beat,args.source)
    if names!=json.loads((args.baseline/"source-split.json").read_text()):
        raise ValueError("Unexpected original source partition.")
    clips,names=partition(clips,names)
    if names!=json.loads((args.v2/"source-split.json").read_text()):
        raise ValueError("Unexpected development split.")
    counts={s:dict(Counter(x.split("/")[0] for x in n)) for s,n in names.items()}
    protocol=dict(source_counts=counts,fit_windows=24000,development_windows_per_track=24,
                  test_windows_per_track=32,test_seed=TEST_SEED,still_rms_rad_s=STILL_MAX,
                  terminal_velocity=0,fit_steps_per_candidate=args.steps,
                  promotion_rule="Fresh balanced MAE must beat endpoint, constrained endpoint and v1, and first-step velocity MAE must beat endpoint and v1.")
    if args.evaluate_existing:
        if protocol!=json.loads((args.out/"protocol.json").read_text()) or names!=json.loads((args.out/"source-split.json").read_text()):
            raise ValueError("Existing checkpoint differs from the frozen protocol.")
    else:
        (args.out/"protocol.json").write_text(json.dumps(protocol,indent=2))
        (args.out/"source-split.json").write_text(json.dumps(names,indent=2))
    geometry=args.baseline/"robot-geometry.npz"
    with np.load(geometry,allow_pickle=False) as data:
        limits=data["limits"]
    fit,_ = sample(clips["fit"],24000,193)
    dev,_ = sample(clips["development"],24,734,equal=True)
    fitter = RuntimeFit(fit,args.device,limits)
    model_path=args.out/"reach-curve.npz"
    if args.evaluate_existing:
        dev_report=json.loads((args.out/"development.json").read_text())
        data=ReachCurve(model_path).params
        if int(data["curve_version"])!=3 or not np.array_equal(data["joint_limits"],fitter.limits):
            raise ValueError("Existing model schema or geometry differs.")
        if not np.array_equal(data["scale"],fitter.scale) or not np.array_equal(data["center"],fitter.center):
            raise ValueError("Existing normalization differs from the fit-only source pool.")
        layers=[]
        for i in range(3):
            w,b=data[f"w{i}"],data[f"b{i}"]
            if i==2:
                factor=np.tile(fitter.scale,4)
                w,b=w*factor[:,None],b*factor
            layer=nn.Linear(w.shape[1],w.shape[0]).to(fitter.device)
            with torch.no_grad():
                layer.weight.copy_(fitter.tensor(w))
                layer.bias.copy_(fitter.tensor(b))
            layers.extend((layer,nn.SiLU()))
        model=nn.Sequential(*layers[:-1]).eval()
        gain=1.
    else:
        model,gain,dev_report=tune(fitter,fitter.pack(fit),fitter.pack(dev),args.steps)
        (args.out/"development.json").write_text(json.dumps(dev_report,indent=2))
        fitter.save(model,gain,model_path)
        shutil.copy2(geometry,args.out/"robot-geometry.npz")
    balanced,indices=sample(clips["test"],32,TEST_SEED,equal=True)
    results,tracks,parity,step=evaluate(fitter,model,gain,balanced,indices,names["test"],args)
    total=results["all"]
    win=bool(dev_report["choice"]["gain"] and all(total["v3"][NAME[0]] < total[k][NAME[0]]
                          for k in ("endpoint","constrained_endpoint","v1"))
             and all(total["v3"][NAME[1]] < total[k][NAME[1]] for k in ("endpoint","v1")))
    (args.out/"test-per-track.json").write_text(json.dumps(tracks,indent=2))
    summary=dict(**protocol,dev_choice=dev_report["choice"],metrics=results,
                 tracks_improved={metric:int(sum(row["v3_minus_endpoint"][metric]<0 for row in tracks))
                                  for metric in NAME},
                 numpy_max_metric_error=parity,max_first_step_error_rad=step,
                 model_sha256=sha(model_path),geometry_sha256=sha(args.out/"robot-geometry.npz"),
                 selected=win)
    (args.out/"training.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("beat","source","baseline","v2","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--steps",type=int,default=1920)
    parser.add_argument("--evaluate-existing",action="store_true")
    run(parser.parse_args())

