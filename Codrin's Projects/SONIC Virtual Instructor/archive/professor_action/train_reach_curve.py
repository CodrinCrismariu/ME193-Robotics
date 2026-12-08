"""Learn transition shapes from speaker-separated BEAT2 and validated Kimodo trajectories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from head_display.reach_curve import basis, ReachCurve


def trajectories(beat, source):
    result = {"train": [], "test": []}
    groups = {"train": [], "test": []}
    for path in sorted((source/"beat50").glob("*.npz")):
        with np.load(path, allow_pickle=False) as packed:
            split = "train" if str(packed["split"]) == "train" else "test"
        with np.load(beat/path.name, allow_pickle=False) as data:
            result[split].append(data["joints"].astype("f4"))
        groups[split].append("BEAT2/"+path.stem)
    for path in sorted((source/"kimodo-validated").glob("*.npz")):
        with np.load(source/"kimodo"/path.name, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            raw = data["qpos"][:, 7:]
            t = np.arange(len(raw)) / float(data["fps"])
            clock = np.arange(0, t[-1], 1/12.5)
            q = np.stack([np.interp(clock, t, col) for col in raw.T], axis=-1).astype("f4")
        # Reserve entire action families, including their mirrors and multi-action children.
        split = "test" if {"lean", "trace"}.intersection(meta["families"]) else "train"
        result[split].append(q)
        groups[split].append("Kimodo/"+path.stem)
    for split in result:
        if not result[split] or any(len(q)<12 or not np.isfinite(q).all() for q in result[split]):
            raise ValueError("Missing or invalid motion sources in "+split)
    return result, groups


def windows(clips, count, seed):
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 1, 19, dtype="f4")
    poses, velocities, durations = [], [], []
    for _ in range(count):
        q = clips[rng.integers(len(clips))]
        width = rng.integers(10, min(len(q)-1, 44) + 1)
        start = rng.integers(len(q)-width)
        ix = start + times * width
        lo = ix.astype(int)
        poses.append(q[lo] + (q[np.minimum(lo+1,len(q)-1)]-q[lo]) * (ix-lo)[:, None])
        end = start + width
        velocities.append([(q[start]-q[max(0,start-1)])*12.5, (q[end]-q[end-1])*12.5])
        durations.append(width/12.5)
    return tuple(np.asarray(x, "f4") for x in (poses, velocities, durations))


def fit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(193); np.random.seed(193)
    torch.set_num_threads(3)
    clips, groups = trajectories(args.beat, args.source)
    p, v, t = windows(clips["train"], args.windows, 193)
    test = windows(clips["test"], 1400, 615)
    center = p.mean(axis=(0,1)); scale = np.maximum(.14,p.std(axis=(0,1)))
    dev = torch.device(args.device)
    def pack(p, v, t):
        return [torch.as_tensor(x,device=dev) for x in ((p-center)/scale, v/scale, t)]
    train, valid = pack(p,v,t), pack(*test)
    B = torch.as_tensor(basis(np.linspace(0,1,p.shape[1])), device=dev)
    phase = torch.linspace(0,1,8,device=dev)[None,:,None]
    sizes = (117,192,192,116)
    net = nn.Sequential(nn.Linear(sizes[0],sizes[1]),nn.SiLU(),nn.Linear(sizes[1],sizes[2]),nn.SiLU(),nn.Linear(sizes[2],sizes[3])).to(dev)
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.001)

    def predict(batch, learned=True, drop=False):
        target, vel, dur = batch
        a,b = target[:,0],target[:,-1]
        tangent = vel*dur[:,None,None]
        if drop:
            tangent = tangent*(torch.rand((*tangent.shape[:2],1), device=dev)>.27)
        x = torch.cat([a,b,tangent.clamp(-12,12).flatten(1),dur.log()[:,None]],dim=-1)
        ctrl = a[:,None]+phase*(b-a)[:,None]
        ctrl[:,1],ctrl[:,6] = a+tangent[:,0]/7,b-tangent[:,1]/7
        if learned:
            ctrl[:,2:6] = ctrl[:,2:6]+net(x).reshape(-1,4,29)
        return B @ ctrl

    for i in range(args.steps):
        idx = torch.randint(len(p),(128,),device=dev)
        batch = [x[idx] for x in train]
        pred = predict(batch,drop=True); error = pred-batch[0]
        loss = torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error),beta=.4)
        loss += .15*(error[:,1:]-error[:,:-1]).abs().mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step()
        if i == 3*args.steps//4:
            for group in opt.param_groups: group["lr"] *= .3
    with torch.inference_mode():
        scale_t = torch.tensor(scale,device=dev)
        error = lambda y: float(((y-valid[0]) * scale_t)[:,1:-1].abs().mean().cpu())
        baseline, fitted = error(predict(valid,False)), error(predict(valid))
    displacement=(p[:,-1]-p[:,0])/scale
    duration_features=np.stack([np.ones(len(p)),np.log1p(np.linalg.norm(displacement,axis=1))],axis=1)
    duration_beta=np.linalg.lstsq(duration_features,np.log(t),rcond=None)[0]
    weights=dict(center=center,scale=scale,duration_beta=duration_beta,
                 duration_range=np.quantile(t,[.05,.95]).astype("f4"))
    for i,l in enumerate(net[::2]):
        weights[f"w{i}"]=l.weight.detach().cpu().numpy()
        weights[f"b{i}"]=l.bias.detach().cpu().numpy()
    path=args.out/"reach-curve.npz"
    np.savez_compressed(path,**weights)
    check=ReachCurve(path)
    poses,vel,duration=test
    j=0
    numpy_output=check(poses[j,0],poses[j,-1],float(duration[j]),*vel[j],hz=18/float(duration[j]))
    with torch.inference_mode():
        reference=predict([u[j:j+1] for u in valid])[0].cpu().numpy()*scale+center
    parity=float(np.abs(numpy_output-reference).max())
    if parity>1e-4:raise ValueError(f"Export mismatch {parity}")
    report=dict(parameters=sum(x.numel() for x in net.parameters()),steps=args.steps,train_windows=args.windows,
                heldout_windows=len(poses), sources={s:dict(Counter(x.split("/")[0] for x in v)) for s,v in groups.items()},
                reserved_families=["lean","trace"],heldout_interior_mae_radians={"endpoint_spline":baseline,"learned":fitted},
                numpy_max_error_radians=parity,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.out/"training.json").write_text(json.dumps(report,indent=2))
    (args.out/"source-split.json").write_text(json.dumps(groups,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--beat",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--steps",type=int,default=2400)
    ap.add_argument("--windows",type=int,default=24000)
    fit(ap.parse_args())
