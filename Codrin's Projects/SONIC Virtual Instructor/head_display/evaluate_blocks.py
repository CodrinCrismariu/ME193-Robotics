"""Evaluate speech, settling, resumption and prefix invariance with local SONIC rollouts."""
import argparse
from concurrent.futures import Future
import json
from pathlib import Path
import threading
import mujoco
import numpy as np
from head_display.block_runtime import BLOCK,BlockPolicy
from motion.sonic import body_metrics,rollout,session,summarize
from motion.speech_features import Meaning


def evaluate(folder,turns,output):
    policy=BlockPolicy(folder)
    meaning=Meaning(1)
    decoder=session("model_decoder")
    g1=mujoco.MjModel.from_xml_path("assets/robot/scene.xml")
    finished=Future();finished.set_result(True)
    rows=[]
    for turn in turns:
        text=json.loads((turn/"voice.json").read_text())["spoken_text"]
        for seed in (12,37):
            state=policy.start(np.random.default_rng(seed))
            z=state.phrase(text,meaning,turn,finished,lambda:None,threading.Event())
            tail=state.settle()
            resumed=state.phrase(text,meaning,turn,finished,lambda:None,threading.Event())[:100]
            q=rollout(np.vstack([z,tail,resumed]),g1,decoder)
            m=body_metrics(g1,q)
            speed=np.linalg.norm(np.diff(m["points"][:,4:6],axis=0)*50,axis=-1).mean(axis=1)
            end=len(z)+len(tail)
            pelvis_speed=np.linalg.norm(np.diff(q[:,:2],axis=0)*50,axis=1)
            row=dict(clip=turn.name,seed=seed,speech_seconds=len(z)/50,quiet_seconds=len(tail)/50,
                  speech_wrist_m_s=round(float(speed[20:len(z)].mean()),3),
                  quiet_wrist_m_s=round(float(speed[end-40:end].mean()),3),
                  quiet_pelvis_m_s=round(float(pelvis_speed[end-40:end].mean()),3),
                  settling_displacement_m=round(float(np.linalg.norm(q[end,:2]-q[len(z),:2])),3),
                  restart_wrist_m_s=round(float(speed[end+20:].mean()),3),**summarize(g1,q))
            rows.append(row)
            print(row,flush=True)
    tests=np.load("data/cospeech.npz",allow_pickle=False)
    held=int(np.flatnonzero(~tests["train"])[0])
    first=0 if held==0 else tests["ends"][held-1]
    prefix=tests["features"][first:first+BLOCK*4].astype("f4")
    def run(features):
        state=policy.start(np.random.default_rng(848))
        return np.concatenate([state.predict(features[i:i+BLOCK]) for i in range(0,len(features),BLOCK)])
    altered=prefix.copy()
    altered[BLOCK*2:]=0
    identical=np.array_equal(run(prefix)[:32],run(altered)[:32])
    assert identical
    output.write_text(json.dumps(dict(identical_prefix=identical,takes=rows),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path);ap.add_argument("turns",type=Path,nargs="+")
    ap.add_argument("--output",required=True,type=Path);args=ap.parse_args()
    evaluate(args.folder,args.turns,args.output)

