"""Audit the project motion labels and score held-out action families on the measured G1 geometry."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import mujoco
import numpy as np

from motion.sonic import ASSETS,ROOT


def audit(output,bundle=None):
    spec=json.loads((output/"protocol.json").read_text(encoding="utf-8-sig"))
    source=ROOT/"data/professor-action"
    labels=set()
    counts={}
    families=set()
    for folder in ("actions","kimodo-validated","kimodo-speech"):
        files=sorted((source/folder).glob("*.npz"));counts[folder]=len(files)
        for path in files:
            with np.load(path,allow_pickle=False) as data:
                if "split" in data and str(data["split"])!="train":continue
                labels.add(str(data["text"]))
                if "meta" in data:
                    meta=json.loads(str(data["meta"]))
                    families.update(meta["families"]);labels.update(meta["texts"])
    labels.update(x["text"] for x in map(json.loads,(source/"action-speech.jsonl").read_text().splitlines()))
    for row in (source/"gesture-language.tsv").read_text(encoding="utf-8-sig").splitlines()[1:]:
        if row.strip():labels.update(row.split("\t")[1].replace("[","").replace("]","").split("|"))
    matches={key:sorted(s for s in labels if any(re.search(pattern,s,re.I) for pattern in cfg["aliases"]))
             for key,cfg in spec["families"].items()}
    frozen=json.loads((output/"frozen.json").read_text())
    bundle=bundle or ROOT/"checkpoints/professor-action/state-aware"
    actual={f:hashlib.sha256((bundle/f).read_bytes()).hexdigest() for f in frozen}
    if actual!=frozen:raise ValueError("Motion checkpoint changed after the holdout was declared")
    result=dict(source_files=counts,unique_labeled_descriptions=len(labels),explicit_kimodo_families=sorted(families),
                matches=matches,weights=frozen,scope=spec["scope"],labels=sorted(labels))
    (output/"training-audit.json").write_text(json.dumps(result,indent=2))
    review_file=output/"reviewed-labels.json"
    reviewed=json.loads(review_file.read_text()) if review_file.exists() else {}
    remaining={k:sorted(set(found)-set(reviewed.get(k,{}))) for k,found in matches.items()}
    result["reviewed_false_positives"]=reviewed;result["unreviewed"]=remaining
    (output/"training-audit.json").write_text(json.dumps(result,indent=2))
    if any(remaining.values()):raise ValueError(remaining)
    print(len(labels),"unique training descriptions searched; no matching labeled demonstrations.",flush=True)


class Landmarks:
    def __init__(self):
        self.m=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        self.d=mujoco.MjData(self.m)
        self.torso=self.m.body("torso_link").id
        self.pelvis=self.m.body("pelvis").id
        self.elbows=[self.m.body(s+"_elbow_link").id for s in ("left","right")]
        self.shoulders=[self.m.body(s+"_shoulder_pitch_link").id for s in ("left","right")]
        self.palms=[self.mesh_geom(s+"_rubber_hand") for s in ("left","right")]
        self.head=self.mesh_geom("head_link")
        self.right_knee=self.m.body("right_knee_link").id

    def mesh_geom(self,name):
        mesh=self.m.mesh(name).id
        return int(np.where((self.m.geom_type==mujoco.mjtGeom.mjGEOM_MESH)&(self.m.geom_dataid==mesh))[0][0])

    def features(self,q):
        self.d.qpos[:]=q
        mujoco.mj_kinematics(self.m,self.d)
        d=self.d
        origin=d.xpos[self.torso];R=d.xmat[self.torso].reshape(3,3)
        hips=d.xpos[self.pelvis];P=d.xmat[self.pelvis].reshape(3,3)
        palms=d.geom_xpos[self.palms]
        return np.vstack(((palms-origin)@R,(d.geom_xpos[self.head]-origin)@R,(palms-hips)@P,
                          (d.xpos[self.elbows]-hips)@P,(d.xpos[self.shoulders[1]]-origin)@R,
                          (d.xpos[self.right_knee]-origin)@R))

    def margin(self,kind,q):
        return float(pose_margins(self.features(q)[None])[kind][0])


def pose_margins(a):
    hand=a[:,:2];pelvic=a[:,3:5]
    hip_offsets=np.array([[.018,.153,.005],[.018,-.153,.005]])
    ear_offsets=np.array([[0,.075,0],[0,-.075,0]])
    fold=np.column_stack([-.015-hand[:,0,1],hand[:,1,1]-.015,hand[:,:,2]-.11,.33-hand[:,:,2],hand[:,:,0]+.02,.24-hand[:,:,0]]).min(1)
    ears=.105-np.linalg.norm(hand-a[:,2:3]-ear_offsets,axis=2).max(1)
    hips=np.minimum(.095-np.linalg.norm(pelvic-hip_offsets,axis=2).max(1),
                    (((a[:,5:7,1]-pelvic[:,:,1])*np.array([1,-1]))-.035).min(1))
    shoulder=np.minimum(.10-np.linalg.norm(hand[:,0]-a[:,7],axis=1),-hand[:,0,1])
    behind=np.column_stack([-.06-pelvic[:,:,0],pelvic[:,:,2]+.06,.18-pelvic[:,:,2],
                            .14-np.linalg.norm(pelvic[:,0]-pelvic[:,1],axis=1)]).min(1)
    knee=np.column_stack([.10-np.linalg.norm(hand[:,0]-a[:,8],axis=1),-hand[:,0,1],
                          np.linalg.norm(hand[:,1]-a[:,8],axis=1)-.12]).min(1)
    towards_top=hand-a[:,2:3]
    crown=np.column_stack([towards_top[:,:,2]-.07,.11-np.linalg.norm(towards_top-[0,0,.105],axis=2).max(1),
                           .18-np.linalg.norm(hand[:,0]-hand[:,1],axis=1)]).min(1)
    return dict(fold=fold,ears=ears,hips=hips,shoulder=shoulder,behind=behind,knee=knee,crown=crown)


def score(output,bundle=None,labels=None):
    audit(output,bundle)
    spec=json.loads((output/"protocol.json").read_text(encoding="utf-8-sig"))
    root=output/"board";receipts=json.loads((root/"timings.json").read_text())
    if labels is not None:
        receipts=[r for r in receipts if r["label"] in labels]
        if set(r["label"] for r in receipts)!=set(labels):raise ValueError("A holdout recording is missing")
    geom=Landmarks();results=[]
    for turn in receipts:
        folder=root/turn["label"];kind=turn["label"].split("-")[0]
        with np.load(folder/"live.npz") as tx:
            q=tx["world_poses"][1:]
            wall=tx["world_epochs"]
            window=(wall>=turn["browser"][0]["epoch"]) & (wall<=turn["browser"][-1]["epoch"]+turn["browser"][-1]["seconds"]+2.)
            sequence=q[window]
        margins=pose_margins(np.stack([geom.features(pose) for pose in sequence]))[kind]
        positive=np.flatnonzero(margins>=0)
        runs=np.split(positive,np.where(np.diff(positive)!=1)[0]+1)
        longest=max(map(len,runs),default=0)/50.
        max_at=int(np.argmax(margins))
        cues=[]
        for f in sorted(folder.rglob("guided-starts.json")):cues.extend(json.loads(f.read_text()))
        results.append(dict(label=turn["label"],target=kind,prompt=(folder/"prompt.txt").read_text(),heard=turn["heard"],
                            response=json.loads((folder/"voice.json").read_text(encoding="utf8"))["spoken_text"],
                            passed=longest>=spec["hold_seconds"],closest_signed_margin_m=round(float(margins[max_at]),4),
                            longest_hold_seconds=longest,closest_world_frame=int(np.flatnonzero(window)[max_at])+1,
                            guided_families=[c["family"] for c in cues],feedback_fraction=turn.get("measured_feedback_fraction")))
    result=dict(passed=sum(r["passed"] for r in results),total=len(results),families=len(spec["families"]),trials=results)
    (output/"results.json").write_text(json.dumps(result,indent=2))
    print(result["passed"],"/",len(results),[(r["label"],r["longest_hold_seconds"]) for r in results],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["audit","score"])
    p.add_argument("output",type=Path);a=p.parse_args();(audit if a.mode=="audit" else score)(a.output)

