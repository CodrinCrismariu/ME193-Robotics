"""Fit and select shrinkage around the endpoint spline using independent source tracks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import torch
from torch import nn

from head_display.reach_curve import ReachCurve, basis
from professor_action.train_reach_curve import trajectories


def group(track):
    domain, name = track.split("/")
    if domain == "BEAT2":
        return domain + "/" + "_".join(name.split("_")[:2])
    return domain + "/" + re.sub(r"-(left|right|none)(?=-|$)", "", name.rsplit("-", 1)[0])


def partition(clips, names):
    development = set()
    for domain, fraction in (("BEAT2", .20), ("Kimodo", .18)):
        groups = {group(name) for name in names["train"] if name.startswith(domain + "/")}
        ordered = sorted(groups, key=lambda name: hashlib.sha256(("reach-v2:" + name).encode()).digest())
        development.update(ordered[:round(len(ordered)*fraction)])
    split_clips = {"test": clips["test"], "fit": [], "development": []}
    split_names = {"test": names["test"], "fit": [], "development": []}
    for clip, name in zip(clips["train"], names["train"], strict=True):
        split = "development" if group(name) in development else "fit"
        split_clips[split].append(clip)
        split_names[split].append(name)
    keys = {key: {group(track) for track in tracks} for key, tracks in split_names.items()}
    assert not keys["fit"] & keys["development"] and not keys["fit"] & keys["test"]
    assert not keys["development"] & keys["test"]
    return split_clips, split_names


def sample(clips, count, seed, equal=False):
    """With equal=False, preserve the v1 RNG calls and test windows exactly."""
    rng = np.random.default_rng(seed)
    phase = np.linspace(0, 1, 19, dtype="f4")
    poses, velocities, durations, track_ids = [], [], [], []
    for i in range(count if not equal else count*len(clips)):
        track = (i//count) if equal else rng.integers(len(clips))
        path = clips[track]
        width = rng.integers(10, min(len(path)-1, 44) + 1)
        start = rng.integers(len(path)-width)
        ix = start + phase*width
        lo = ix.astype(int)
        poses.append(path[lo] + (path[np.minimum(lo+1,len(path)-1)]-path[lo])*(ix-lo)[:,None])
        end = start+width
        velocities.append([(path[start]-path[max(0,start-1)])*12.5,
                           (path[end]-path[end-1])*12.5])
        durations.append(width/12.5)
        track_ids.append(track)
    return tuple(np.asarray(x, "f4") for x in (poses, velocities, durations)), np.array(track_ids)


class ResidualFit:
    def __init__(self, fit, device):
        poses, _, durations = fit
        self.device = torch.device(device)
        self.center = poses.mean(axis=(0,1))
        self.scale = np.maximum(.14, poses.std(axis=(0,1)))
        self.center_t = self.tensor(self.center)
        self.scale_t = self.tensor(self.scale)
        self.phases = torch.linspace(0,1,8,device=self.device)[None,:,None]
        self.clock = self.tensor(basis(np.linspace(0,1,19)))
        travel = np.linalg.norm((poses[:,-1]-poses[:,0])/self.scale, axis=1)
        features = np.stack([np.ones(len(poses)),np.log1p(travel)],axis=1)
        self.duration_beta = np.linalg.lstsq(features,np.log(durations),rcond=None)[0]
        self.duration_range = np.quantile(durations,[.05,.95]).astype("f4")

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device)

    def pack(self, source):
        poses, velocities, duration = source
        # The runtime places round(50*seconds) subdivisions across each curve.
        dt = duration/np.maximum(1,np.rint(50*duration))
        first = basis(dt/duration)
        last = basis(1-dt/duration)
        return tuple(self.tensor(x) for x in (poses, velocities, duration, first, last, dt))

    def controls(self, target, velocity, duration):
        start, end = target[:,0], target[:,-1]
        tangent = velocity*duration[:,None,None]
        controls = start[:,None]+self.phases*(end-start)[:,None]
        controls[:,1],controls[:,6] = start+tangent[:,0]/7,end-tangent[:,1]/7
        features = torch.cat(((start-self.center_t)/self.scale_t,
                              (end-self.center_t)/self.scale_t,
                              (tangent/self.scale_t).clamp(-12,12).flatten(1),
                              duration.log()[:,None]),dim=1)
        return controls, features

    def errors(self, batch, network=None, gain=1., zero_end=False, mask=None):
        target, velocity, duration, first, last, dt = batch
        if zero_end:
            velocity = velocity.clone()
            velocity[:,1] = 0
        if mask is not None:
            velocity = velocity * mask
        controls, features = self.controls(target,velocity,duration)
        offset = None
        if network is not None:
            offset = network(features).reshape(-1,4,29)*gain
            controls[:,2:6] = controls[:,2:6]+offset
        interior = (self.clock@controls-target)[:,1:-1].abs().mean((1,2))
        initial = ((first[:,None]@controls).squeeze(1)-target[:,0])/dt[:,None]
        terminal = (target[:,-1]-(last[:,None]@controls).squeeze(1))/dt[:,None]
        start_error = (initial-velocity[:,0]).abs().mean(1)
        end_error = (terminal-velocity[:,1]).abs().mean(1)
        metrics = torch.stack((interior,start_error,end_error), dim=1)
        return metrics, offset

    @torch.inference_mode()
    def predict_metrics(self, batch, network=None, gain=1.):
        return np.stack([self.errors(batch,network,gain,zero_end)[0].cpu().numpy()
                         for zero_end in (False,True)],axis=1)

    def export(self, network, gain, dest):
        result = dict(center=self.center, scale=self.scale, duration_beta=self.duration_beta,
                      duration_range=self.duration_range)
        for index, layer in enumerate(network[::2]):
            weight,bias = (v.detach().cpu().numpy() for v in (layer.weight,layer.bias))
            if index == 2:
                factor = gain/np.tile(self.scale,4)
                weight,bias = weight*factor[:,None],bias*factor
            result[f"w{index}"],result[f"b{index}"] = weight,bias
        np.savez_compressed(dest,**result)


def predict_v1(fitter, checkpoint, batch):
    data = ReachCurve(checkpoint).params
    layers = []
    for i in range(3):
        size = data[f"w{i}"].shape
        layer = nn.Linear(size[1],size[0]).to(fitter.device)
        with torch.no_grad():
            layer.weight.copy_(fitter.tensor(data[f"w{i}"]))
            layer.bias.copy_(fitter.tensor(data[f"b{i}"]))
        layers.extend((layer,nn.SiLU()))
    network = nn.Sequential(*layers[:-1]).eval()
    center, scale = fitter.center_t, fitter.scale_t
    fitter.center_t,fitter.scale_t = fitter.tensor(data["center"]),fitter.tensor(data["scale"])
    with torch.no_grad():
        final = network[-1]
        output_scale = fitter.scale_t.repeat(4)
        final.weight.mul_(output_scale[:,None])
        final.bias.mul_(output_scale)
    try:
        return fitter.predict_metrics(batch,network)
    finally:
        fitter.center_t,fitter.scale_t = center,scale


def stats(results):
    modes = ("both_measured","start_measured_end_zero")
    metrics = ("interior_mae_rad","initial_velocity_mae_rad_s","terminal_velocity_mae_rad_s")
    return {mode: {key: float(results[:,i,j].mean()) for j,key in enumerate(metrics)}
            for i,mode in enumerate(modes)}


def train_model(fitter, fit, dev, base_dev, steps):
    chosen = None
    trials = []
    for continuity in (.025,.10):
        torch.manual_seed(193)
        layers = (117,128,128,116)
        network = nn.Sequential(nn.Linear(layers[0],layers[1]),nn.SiLU(),
                                nn.Linear(layers[1],layers[2]),nn.SiLU(),
                                nn.Linear(layers[2],layers[3])).to(fitter.device)
        nn.init.zeros_(network[-1].weight)
        nn.init.zeros_(network[-1].bias)
        optim = torch.optim.AdamW(network.parameters(),lr=.0008,weight_decay=.01)
        for step in range(1,steps+1):
            idx = torch.randint(len(fit[0]),(128,),device=fitter.device)
            mask = (torch.rand((len(idx),2,1),device=fitter.device)
                    > fitter.tensor(np.array([.08,.42],dtype="f4"))[None,:,None])
            metrics, offset = fitter.errors(tuple(x[idx] for x in fit),network,mask=mask)
            loss = metrics[:,0].mean() + continuity*metrics[:,1].mean()
            loss = loss + .012*metrics[:,2].mean() + .025*offset.abs().mean()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(),1)
            optim.step()
            if step in (steps//8,steps//4,steps//2,steps):
                for gain in (.25,.5,.75,1.):
                    values = fitter.predict_metrics(dev,network,gain)
                    diff = values.mean(0) - base_dev.mean(0)
                    # Rank with a three-frame time scale, balanced across both runtime inputs.
                    # A large MAE regression in either mode rules out a trial.
                    score = float(np.mean(diff[:,0]+.06*diff[:,1]))
                    valid = bool((diff[:,0]<0).all() and (diff[:,1]<0).all())
                    trials.append(dict(step=step,continuity_weight=continuity,gain=gain,
                                       score=score,eligible=valid,metrics=stats(values)))
                    if valid and (chosen is None or score < chosen[0]["score"]):
                        chosen = (trials[-1], {k:v.detach().clone() for k,v in network.state_dict().items()})
            if step == steps//2:
                for param in optim.param_groups:
                    param["lr"] *= .4
    if chosen is None:
        return network,0.,dict(eligible=False,reason="No dev candidate improved both metrics in both modes."),trials
    selection,state = chosen
    network.load_state_dict(state)
    return network,selection["gain"],selection,trials


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3)
    clips,names = trajectories(args.beat,args.source)
    prior_names = json.loads((args.baseline/"source-split.json").read_text())
    if names != prior_names:
        raise ValueError("The motion sources differ from the v1 protocol.")
    clips,names = partition(clips,names)
    (args.out/"source-split.json").write_text(json.dumps(names,indent=2))
    print("Frozen source counts", {s:dict(Counter(n.split("/")[0] for n in rows))
                                    for s,rows in names.items()},flush=True)
    fit,_ = sample(clips["fit"],24000,193)
    dev,_ = sample(clips["development"],24,734,equal=True)
    fitter = ResidualFit(fit,args.device)
    train,development = fitter.pack(fit),fitter.pack(dev)
    baseline_dev = fitter.predict_metrics(development)
    net,gain,selection,trials = train_model(fitter,train,development,baseline_dev,args.steps)

    path = args.out/"reach-curve.npz"
    fitter.export(net,gain,path)
    scored = dict(chosen=selection,baseline=stats(baseline_dev),dev_trials=trials)
    (args.out/"development.json").write_text(json.dumps(scored,indent=2))

    # The exact v1 test and the equal-window per-track test are both scored after selection.
    legacy,_ = sample(clips["test"],1400,615)
    grouped,ids = sample(clips["test"],28,2308,equal=True)
    old = args.baseline/"reach-curve.npz"
    results = {}
    per_track = []
    export = ReachCurve(path)
    parity = []
    for label,windows in (("legacy_1400",legacy),("balanced_1400",grouped)):
        batch = fitter.pack(windows)
        a = fitter.predict_metrics(batch)
        b = predict_v1(fitter,old,batch)
        c = fitter.predict_metrics(batch,net,gain)
        results[label] = {name:stats(value) for name,value in
                          (("endpoint",a),("v1",b),("v2",c))}
        if label == "balanced_1400":
            for idx,name in enumerate(names["test"]):
                per_track.append(dict(name=name,group=group(name),
                                      endpoint=stats(a[ids==idx]),v1=stats(b[ids==idx]),
                                      v2=stats(c[ids==idx]),v2_minus_endpoint=stats((c-a)[ids==idx])))
            for domain in ("BEAT2","Kimodo"):
                subset=np.array([name.startswith(domain+"/") for name in names["test"]])[ids]
                results[domain] = {name:stats(value[subset]) for name,value in
                                   (("endpoint",a),("v1",b),("v2",c))}
        for idx in range(16):
            target,vel,duration = (x[idx] for x in windows)
            output=export(target[0],target[-1],float(duration),*vel,hz=18/float(duration))
            with torch.no_grad():
                sliced = tuple(x[idx:idx+1] for x in batch)
                ctrl,x = fitter.controls(*sliced[:3])
                ctrl[:,2:6]+=gain*net(x).reshape(-1,4,29)
                compare=(fitter.clock@ctrl)[0].cpu().numpy()
            parity.append(float(np.max(np.abs(output-compare))))
    if max(parity)>1e-4:
        raise ValueError(f"NumPy runtime parity failed: {max(parity)}")
    baseline = results["legacy_1400"]["endpoint"]["both_measured"]["interior_mae_rad"]
    v1 = results["legacy_1400"]["v1"]["both_measured"]["interior_mae_rad"]
    if abs(baseline-.067738816)<1e-5 and abs(v1-.076337315)<1e-5:
        shutil.copy2(args.baseline/"robot-geometry.npz",args.out/"robot-geometry.npz")
    else:
        raise ValueError(f"Could not reproduce v1 control metrics: {baseline}, {v1}")
    paired = {}
    for mode, metrics in per_track[0]["v2_minus_endpoint"].items():
        paired[mode] = {}
        for metric in metrics:
            changes = np.array([r["v2_minus_endpoint"][mode][metric] for r in per_track])
            paired[mode][metric] = dict(improved=int((changes<0).sum()),tracks=len(changes),
                                      median_delta=float(np.median(changes)))
    report = dict(source_counts={s:dict(Counter(n.split("/")[0] for n in rows)) for s,rows in names.items()},
                  source_units={s:sorted({group(n) for n in rows}) for s,rows in names.items()},
                  reserved_families=["lean","trace"],window_seeds=dict(fit=193,development=734,legacy=615,balanced=2308),
                  fit_windows=len(fit[0]),dev_windows=len(dev[0]),selection=selection,
                  test=results,paired_per_track=paired,numpy_max_error_rad=max(parity),
                  checkpoint_sha256=sha(path),geometry_sha256=sha(args.out/"robot-geometry.npz"))
    (args.out/"test-per-track.json").write_text(json.dumps(per_track,indent=2))
    (args.out/"training.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="source_units"},indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("beat","source","baseline","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--steps",type=int,default=1920)
    run(parser.parse_args())

