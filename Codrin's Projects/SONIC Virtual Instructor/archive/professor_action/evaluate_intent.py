"""Check command recognition in muted SONIC rollouts with a separate trajectory classifier."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from sonic import ASSETS,ROOT,body_metrics,rollout,session

def signature(sim,trajectory):
    # Each observation is in the initial heading or the moving pelvis frame.
    q=trajectory[::4].astype("f8")
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    m=body_metrics(sim,q)
    wrist=(m["local"][:,4:6]-m["local"][:,2:4]).reshape(len(q),6)
    cs,sn=np.cos(m["yaw"][0]),np.sin(m["yaw"][0])
    pos=(q[:,:2]-q[0,:2])@np.array([[cs,-sn],[sn,cs]])
    obs=np.column_stack([pos,q[:,2],m["yaw"]-m["yaw"][0],m["pitch"],wrist,q[:,7:]])
    raw=[]
    for start,stop in ((0,1.3),(1.3,2.8),(2.8,4),(4,5.8),(5.8,8),(0,4),(0,8)):
        i=min(len(obs)-1,round(start*12.5))
        z=obs[i:max(i+1,round(stop*12.5))]
        raw.extend([z.mean(0),z.min(0),z.max(0),z[-1]-z[0]])
    return np.concatenate(raw)

def build(output):
    sim=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    dec=session("model_decoder");features=[];families=[];sides=[];fold=[]
    for file in sorted((ROOT/"data/professor-action/kimodo-validated").glob("*.npz")):
        with np.load(file) as d:
            m=json.loads(str(d["meta"]))
            features.append(signature(sim,d["pose"]))
        families.append(";".join(m["families"]));sides.append(m["side"]);fold.append(m["sample"])
    train=[r for r in json.loads((ASSETS/"beat2/manifest.json").read_text()) if r["split"]=="train"]
    for i,row in enumerate(train[::4]):
        with np.load(ROOT/"data/professor-action/beat50"/(row["id"]+".npz")) as d:
            frames=d["fsq"]
            start=len(frames)//3
            q=rollout(frames[start:start+100].reshape(-1,64).astype("f4")/16,sim,dec)
        features.append(signature(sim,q));families.append("co-speech");sides.append("none");fold.append(i%4)
    np.savez_compressed(output,features=features,families=families,sides=sides,fold=fold)

def run(a):
    if not a.corpus.is_file():build(a.corpus)
    sim=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    truth=json.loads((a.trials/"motion-test-key.json").read_text())
    results={"method":"Independent ExtraTrees classifier on ordered time windows of 50 Hz G1 poses",
             "validation":"Fourth Kimodo sample and separate BEAT2 training clips, excluded from classifier fit in this check"}
    with np.load(a.corpus) as d:
        x=d["features"];fold=d["fold"]
        for name in ("families","sides"):
            labels=d[name]
            keep=np.ones(len(x),bool) if name=="families" else labels!="none"
            train=keep&(fold!=3);test=keep&(fold==3)
            if not np.any(test):raise ValueError("No held-back teacher data")
            clf=ExtraTreesClassifier(n_estimators=160,random_state=193,n_jobs=2,class_weight="balanced")
            clf.fit(x[train],labels[train])
            results[name+"_teacher_accuracy"]=float(np.mean(clf.predict(x[test])==labels[test]))
            clf.fit(x[keep],labels[keep])
            for row in truth:
                with np.load(a.trials/f"trial-{row['trial']:02d}.npz") as take:
                    prediction=clf.predict(signature(sim,take["qpos"])[None])[0]
                row["predicted_"+name]=str(prediction)
    for row in truth:
        expected=row["expected"]
        def normalized(s):
            if s in ("step back","step forward"):return s.replace(" ","_")
            return s.replace("turn right","turn").removeprefix("left ").removeprefix("right ").replace("high five","high_five")
        row["family_match"]=row["predicted_families"]==";".join(normalized(s) for s in expected.split(";"))
        side=next((s for s in ("left","right") if expected.startswith(s+" ")),None)
        row["side_match"]=row["predicted_sides"]==side if side else None
    results["exact_families"]=sum(r["family_match"] for r in truth)
    results["sided_trials"]=sum(r["side_match"] is not None for r in truth)
    results["correct_side"]=sum(r["side_match"] is True for r in truth)
    results["trials"]=truth
    (a.trials/"motion-identification.json").write_text(json.dumps(results,indent=2))
    print({k:v for k,v in results.items() if k!="trials"})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=ROOT/"runs/professor-action/recognition-teachers.npz")
    p.add_argument("--trials",type=Path);p.add_argument("--prepare",action="store_true");args=p.parse_args()
    if args.prepare:build(args.corpus)
    else:run(args)

