"""Compare free-running policies on the same capture windows and professor recording."""
import argparse
from concurrent.futures import Future
import json
from pathlib import Path
from threading import Event

import mujoco
import numpy as np
import soundfile as sf

from action_head.review import encode_panel
from head_display.block_runtime import BlockPolicy
from head_display.token_runtime import TokenPolicy
from sonic import ASSETS,ROOT,body_metrics,rollout,session
from speech_features import Meaning

def foot_positions(sim,qpos):
    d=mujoco.MjData(sim)
    ids=[sim.body(side+"_ankle_roll_link").id for side in ("left","right")]
    points=[]
    for pose in qpos:
        d.qpos[:]=pose;mujoco.mj_kinematics(sim,d);points.append(d.xpos[ids].copy())
    return np.array(points)

def summarize(sim,q,n,stance):
    m=body_metrics(sim,q);w=m["points"][:,4:6]-m["points"][:,:1]
    speed=np.linalg.norm(np.diff(w,axis=0),axis=-1)*50
    feet=foot_positions(sim,q)
    # Longest horizontal excursion in each continuous reference stance interval.
    drifts=[]
    for side in (0,1):
        edges=np.flatnonzero(np.diff(np.r_[False,stance[:,side],False]))
        for a,b in edges.reshape(-1,2):
            if b-a>=5:
                xy=feet[a:b+1,side,:2];drifts.append(np.linalg.norm(xy-xy[0],axis=1).max())
    corr=np.corrcoef(speed[:n].T)[0,1] if np.min(speed[:n].std(0))>1.e-8 else 0.
    return dict(wrist_m_s=float(speed[:n].mean()),wrist_correlation=float(corr),
             planted_foot_drift_m=float(np.mean(drifts)) if drifts else None,
             final_wrist_m_s=float(speed[-25:].mean()),min_pelvis_m=float(q[:,2].min()))

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    policies={"Earlier decoupled":BlockPolicy(ROOT/"runs/action-head/deployed-original"),"Motion tokens":TokenPolicy(a.model)}
    sim=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"));dec=session("model_decoder")
    rows=[];manifest=json.loads((ASSETS/"beat2/manifest.json").read_text())
    for entry in manifest:
        if entry["split"]=="train":continue
        with np.load(ROOT/"data/professor-action/beat50"/(entry["id"]+".npz")) as d:
            x=d["features"].astype("f4")
            quiet=(x[:,392]<.5)&(x[:,384]<.02)
            pauses=np.flatnonzero(np.convolve(quiet,np.ones(7),mode="same")>=7)
            center=next((t for t in pauses if 40<t<len(x)-52),len(x)//2)
            a0=center-34;x=x[a0:a0+92]
            seq=d["fsq"][a0:a0+92].reshape(-1,64).astype("f4")/16
        ref=rollout(seq,sim,dec);feet=foot_positions(sim,ref)
        stance=np.linalg.norm(np.diff(feet[:,:,:2],axis=0),axis=2)*50<.06
        rows.append(dict(id=entry["id"],policy="Source SONIC",**summarize(sim,ref,len(seq),stance)))
        for label,policy in policies.items():
            state=policy.start(np.random.default_rng(193))
            frames=np.concatenate([state.predict(x[i:i+4]) for i in range(0,len(x),4)])
            tail=state.settle();q=rollout(np.vstack([frames,tail]),sim,dec)
            rows.append(dict(id=entry["id"],policy=label,**summarize(sim,q,len(seq),stance)))
    (a.out/"heldout.json").write_text(json.dumps(rows,indent=2))
    print({label:round(float(np.median([r["wrist_m_s"] for r in rows if r["policy"]==label])),3) for label in ("Source SONIC",*policies)},flush=True)
    source=ROOT/"runs/mouth-speech-review/stereo";y,sr=sf.read(source/"voice.wav",dtype="float32")
    text=json.loads((source/"voice.json").read_text())["spoken_text"]
    res=Future();res.set_result(True);meaning=Meaning(threads=1);panels=[]
    for label,policy in policies.items():
        state=policy.start(np.random.default_rng(193))
        z=state.phrase(text,meaning,source,res,lambda:None,Event());tail=state.settle()
        panels.append((label,"g1",rollout(np.vstack([z,tail]),sim,dec)))
    encode_panel(a.out/"matched-professor.mp4",[dict(name="Same Qwen professor recording",audio=np.r_[y,np.zeros(round(len(tail)*sr/50))],sr=sr,panels=panels)],azimuth=142.)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())

