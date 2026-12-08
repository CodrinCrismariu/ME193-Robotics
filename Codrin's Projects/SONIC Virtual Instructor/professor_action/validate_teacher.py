"""Filter raw Kimodo G1 trajectories through SONIC physics and preserve their true timing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from professor_action.action_examples import prompt_vector
from reference_track import to_control_rate,track_reference
from sonic import ASSETS,ROOT,body_metrics,session
from speech_features import Meaning

worker=None
def process(args):
    global worker
    file,folder=args;src=file.stem;out=folder/(src+".npz")
    reject=folder/(src+".reject.json")
    if out.exists() or reject.exists():return
    if worker is None:
        m=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        worker=(m,session("model_encoder"),session("model_decoder"),Meaning(threads=1))
    sim,enc,dec,meaning=worker
    with np.load(file,allow_pickle=False) as d:
        raw=d["qpos"];fps=float(d["fps"]);meta=json.loads(str(d["meta"]))
    joints,rot=to_control_rate(raw[:,7:],raw[:,3:7],fps)
    toks,pose=track_reference(joints,rot,sim,enc,dec)
    times=np.arange(len(joints))/50.;src_t=np.arange(len(raw))/fps
    xyz=np.stack([np.interp(times,src_t,col) for col in raw[:,:3].T],1)
    q=np.c_[xyz,Rotation.from_matrix(rot).as_quat()[:,[3,0,1,2]],joints]
    ref=body_metrics(sim,q);pred=body_metrics(sim,pose[:-1])
    local=pred["local"];r=ref["local"]
    wrist_error=np.linalg.norm((local[:,4:6]-local[:,2:4])-(r[:,4:6]-r[:,2:4]),axis=-1)
    outcome=dict(min_pelvis=float(pose[:,2].min()),median_wrist_error=float(np.median(wrist_error)),
                 source=meta["id"],side=meta["side"],families=meta["families"])
    reason=None
    if outcome["min_pelvis"]<.47 or outcome["median_wrist_error"]>.14:reason="balance or tracking"
    if np.max(joints.std(axis=0))<.025 and meta["families"]!=["listen"]:reason="static trajectory"
    # Check recognizable direction and height for the two previously confused gestures.
    if meta["families"] in (["handshake"],["high_five"]):
        side=int(meta["side"]=="right")
        rel=local[:,4+side]-local[:,2+side]
        other=local[:,5-side]-local[:,3-side]
        if meta["families"]==["high_five"] and (rel[:,2].max()<.04 or rel[:,2].max()-other[:,2].max()<.07):reason="high five not raised on requested side"
        if meta["families"]==["handshake"] and (rel[:,0].max()<.16 or rel[:,2].max()>.13 or rel[:,0].max()-other[:,0].max()<.035):reason="handshake reach ambiguous"
    if meta["families"]==["bow"] and np.rad2deg(np.max(pred["pitch"])-pred["pitch"][0])<12:reason="bow too shallow"
    if reason:
        reject.write_text(json.dumps(dict(**outcome,reason=reason)));return
    prompt=" then ".join(meta["texts"])
    n=len(toks)//4
    tmp=out.with_suffix(".partial.npz")
    np.savez_compressed(tmp,fsq=np.rint(toks[:4*n]*16).astype("i1").reshape(n,4,64),features=np.zeros((n,394),"f2"),
        prompt=prompt_vector(meaning,prompt),split="train",text=prompt,source=meta["model"],meta=json.dumps(meta),
        quality=json.dumps(outcome),pose=pose[:4*n].astype("f2"))
    os.replace(tmp,out)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    files=[f for f in sorted(a.source.glob("*.npz")) if not f.name.endswith(".part.npz") and not (a.out/f.name).exists() and not (a.out/(f.stem+".reject.json")).exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        for i,_ in enumerate(pool.map(process,[(f,a.out) for f in files]),1):
            if i%10==0:print(i,len(files),flush=True)

