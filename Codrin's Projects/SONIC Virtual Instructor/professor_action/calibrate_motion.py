"""Choose stochastic decoding on training-speaker calibration clips with the SONIC simulator."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco

from head_display.token_runtime import TokenPolicy
from sonic import ASSETS,ROOT,body_metrics,rollout,session

def metrics(sim,q):
    m=body_metrics(sim,q);points=m["points"][:,4:6]-m["points"][:,:1]
    velocity=np.diff(points,axis=0)*50
    speed=np.linalg.norm(velocity,axis=-1)
    return np.array([speed.mean(),np.linalg.norm(np.diff(velocity,axis=0),axis=-1).mean(),
                     float(np.mean(abs(speed[:,0]-speed[:,1]))),np.linalg.norm(q[-1,:2]-q[0,:2])])

def run(a):
    model=TokenPolicy(a.model);sim=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"));dec=session("model_decoder")
    entries=json.loads((ASSETS/"beat2/manifest.json").read_text());chosen=[];speakers=set()
    for row in entries:
        if row["split"]=="train" and row["speaker"] not in speakers:
            speakers.add(row["speaker"]);chosen.append(row["id"])
        if len(chosen)==a.clips:break
    records=[];temps=[float(x) for x in a.temperatures.split(",")]
    for ident in chosen:
        with np.load(ROOT/"data/professor-action/beat50"/(ident+".npz")) as d:
            features=d["features"].astype("f4");blocks=d["fsq"]
            starts=[len(features)//2]
            if a.speech_and_pause:
                quiet=(features[:,392]<.5)&(features[:,384]<.02)
                centers=np.flatnonzero(np.convolve(quiet,np.ones(7),mode="same")>=7)
                center=next((t for t in centers if 40<t<len(features)-52),None)
                if center is not None:starts.append(center-34)
            for t in starts:
                x=features[t:t+72];target=blocks[t:t+72].reshape(-1,64).astype("f4")/16
                source=metrics(sim,rollout(target,sim,dec))
                for temp in temps:
                    state=model.start(np.random.default_rng(193));model.temperature=temp
                    z=state.predict(x);m=metrics(sim,rollout(z,sim,dec))
                    error=np.abs(np.log((m+.01)/(source+.01)))
                    records.append(dict(clip=ident,start=int(t),temp=temp,source=source.tolist(),generated=m.tolist(),
                                        score=float(error@np.array([.42,.30,.20,.08]))))
    scores={v:np.median([r["score"] for r in records if r["temp"]==v]) for v in temps}
    choice=min(scores,key=scores.get)
    np.savez(a.model/"action-config.npz",context=model.context,vocab=model.vocab,temperature=choice)
    (a.model/"calibration.json").write_text(json.dumps(dict(training_speakers=chosen,temperature=choice,details=records),indent=2))
    print(scores,"selected",choice)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--clips",type=int,default=5);p.add_argument("--temperatures",default=".35,.6,.85,1.1")
    p.add_argument("--speech-and-pause",action="store_true");run(p.parse_args())

