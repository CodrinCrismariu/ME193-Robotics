"""Encode continuous 50 Hz BEAT2 trajectories, preserving clip and speaker boundaries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from action_head.captures import SOURCE, capture
from prepare_motion import BatchEncoder
from reference_track import to_control_rate
from sonic import ASSETS, ROOT, g1_observations
from whole_body import WholeBodyRetarget

OUT = ROOT/"data/professor-action/beat50"
worker=None
def encode(entry):
    global worker
    ident=entry["id"];dest=OUT/(ident+".npz")
    if dest.is_file():return ident
    if worker is None:
        import torch
        torch.set_num_threads(1)
        model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        worker=WholeBodyRetarget(model),BatchEncoder()
    retarget,encoder=worker
    q,quat,_,_=retarget(capture(ident))
    q,mats=to_control_rate(q,quat,30.)
    quat=Rotation.from_matrix(mats).as_quat()[:,[3,0,1,2]]
    with np.load(ROOT/"data/cospeech_clips"/(ident+".npz")) as f:
        features=f["features"]
    n=min(len(features),len(q)//4)
    if abs(len(q)/4-len(features))>2:raise ValueError(ident+" duration mismatch")
    codes=[]
    for a in range(0,4*n,512):
        obs=g1_observations(q,quat,np.arange(a,min(a+512,4*n)))
        if not a:encoder.verify(obs[:2])
        codes.append(encoder(obs))
    frames=np.concatenate(codes).reshape(n,4,64)
    if not np.isfinite(frames).all() or np.any(np.abs(16*frames-np.rint(16*frames))>1.e-5):
        raise ValueError("Non-native SONIC data")
    partial=dest.with_suffix(".partial.npz")
    np.savez_compressed(partial,fsq=np.rint(16*frames).astype("i1"),features=features[:n].astype("f2"),speaker=entry["speaker"],split=entry["split"])
    os.replace(partial,dest)
    return ident

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--workers",type=int,default=2)
    a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    entries=json.loads((SOURCE/"manifest.json").read_text())
    with ProcessPoolExecutor(a.workers) as pool:
        for i,name in enumerate(pool.map(encode,entries),1):print(i,name,flush=True)

