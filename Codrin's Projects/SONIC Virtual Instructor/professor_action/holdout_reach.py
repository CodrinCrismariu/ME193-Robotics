"""Check the held-out geometric targets against G1 joint limits. This is scoring-only IK."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from professor_action.novel_eval import Landmarks,pose_margins


def measure(out):
    landmarks=Landmarks();rng=np.random.default_rng(19331)
    joint_ranges=landmarks.m.jnt_range[1:]
    neutral=landmarks.m.qpos0.copy()
    neutral[3]=1.
    results={}
    for family in ("shoulder","behind","knee","crown"):
        active=np.arange(0 if family=="knee" else 12,29)
        lo,hi=joint_ranges[active].T
        q=neutral.copy()
        def objective(x):
            q[7+active]=x
            f=landmarks.features(q)
            if family=="behind":
                xyz=f[3:5]-np.array([[-.12,.045,.03],[-.12,-.045,.03]])
            elif family=="crown":
                xyz=f[:2]-f[2]-np.array([[0,.055,.10],[0,-.055,.10]])
            elif family=="shoulder":
                xyz=f[0]-f[7]
            else:
                xyz=np.r_[f[0]-f[8],max(0.,f[0,1]+.04),max(0.,.17-np.linalg.norm(f[1]-f[8]))]
            return np.r_[xyz.flatten(),.003*x]
        best=-np.inf
        for attempt in range(8):
            start=np.clip(rng.normal(0,.28,len(active)),lo+1e-5,hi-1e-5)
            fit=least_squares(objective,start,bounds=(lo,hi),max_nfev=95)
            q[7+active]=fit.x
            margin=float(pose_margins(landmarks.features(q)[None])[family][0]);best=max(best,margin)
            if best>.005:break
        results[family]=dict(geometrically_reachable=best>=0,margin_m=round(best,5))
    (out/"reachability.json").write_text(json.dumps(dict(scope="Joint-limit-constrained kinematic reachability only; targets were never sent to the controller or the training pipeline.",results=results),indent=2))
    print(results,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);measure(p.parse_args().root)

