"""Score the predeclared relation holdouts and check accidental examples in movement training."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from professor_action.contact_protocol import NEW
from professor_action.novel_eval import Landmarks
from professor_action.reach_benchmark import read, simulate
from head_display.spatial_reach import SpatialReach
from motion.sonic import REST, session


class TransferMetric:
    def __init__(self, model, bundle):
        self.m=model
        self.d=mujoco.MjData(model)
        with np.load(bundle/"robot-geometry.npz") as geom:
            self.names={str(k):i for i,k in enumerate(geom["names"])}
            self.bodies=geom["bodies"];self.offsets=geom["offsets"]

    def points(self,poses):
        result=[]
        for q in poses:
            self.d.qpos[:]=q;mujoco.mj_kinematics(self.m,self.d)
            xyz=self.d.xpos[self.bodies]+(self.d.xmat[self.bodies].reshape(-1,3,3)@self.offsets[:,:,None])[:,:,0]
            result.append((xyz-self.d.xpos[1])@self.d.xmat[1].reshape(3,3))
        return np.asarray(result)

    def margin(self,points,slots):
        hands,part,side,relation=slots
        margins=[]
        for hand in (("left","right") if hands=="both" else (hands,)):
            anchor=part if side=="mid" else (hand if side=="bilateral" else side)+"_"+part
            delta=points[:,self.names[hand+"_palm"]]-points[:,self.names[anchor]]
            if relation=="near":
                margins.append(.10-np.linalg.norm(delta,axis=1))
            else:
                axes={"front":(0,1),"back":(0,-1),"top":(2,1),"bottom":(2,-1),
                      "outer":(1,-1 if anchor.startswith("right_") else 1),
                      "inner":(1,1 if anchor.startswith("right_") else -1)}
                axis,direction=axes[relation]
                projection=delta[:,axis]*direction
                across=np.delete(delta,axis,axis=1)
                margins.append(np.minimum.reduce([projection-.045,.22-projection,.12-np.linalg.norm(across,axis=1)]))
        return np.min(margins,axis=0)


def hold(margin,hz):
    ticks=np.flatnonzero(margin>=0)
    runs=np.split(ticks,np.flatnonzero(np.diff(ticks)!=1)+1)
    return max(map(len,runs),default=0)/hz


def protocol(path):
    if path is None:
        return NEW
    cases = {}
    for label, (prompt, expected) in read(path).items():
        cases[label] = (prompt, tuple(expected) if isinstance(expected, list) else expected)
    return cases


def source_audit(a,metric):
    split=read(a.bundle/"source-split.json")["train"]
    specs={k:s for k,(_,s) in protocol(a.cases).items() if isinstance(s,tuple)}
    found={k:[] for k in specs}
    for item in split:
        source,name=item.split("/")
        if source=="BEAT2":
            with np.load(a.beat/(name+".npz")) as d:q=d["joints"]
            hz=12.5
        else:
            with np.load(a.source/"kimodo"/(name+".npz")) as d:q=d["qpos"][:,7:];hz=float(d["fps"])
            # Same temporal grid and interpolation as the posture prior's training data.
            t=np.arange(len(q))/hz
            clock=np.arange(0,t[-1],1/12.5)
            q=np.stack([np.interp(clock,t,x) for x in q.T],axis=1);hz=12.5
        poses=np.zeros((len(q),36));poses[:,3]=1;poses[:,7:]=q
        points=metric.points(poses)
        for label,slots in specs.items():
            if hold(metric.margin(points,slots),hz)>=.28:found[label].append(item)
    report={"track_count":len(split),"hold_s":.28,"accidental_geometry_matches":found}
    a.audit.write_text(json.dumps(report,indent=2))
    print("Incidental examples", {k:len(v) for k,v in found.items()},flush=True)


def evaluate(a,metric):
    a.out.mkdir(parents=True,exist_ok=True)
    archive=read(a.language)["rows"]
    if isinstance(archive,list):archive={r["label"]:r for r in archive}
    audit=read(a.audit)["accidental_geometry_matches"]
    net=SpatialReach(a.bundle);landmarks=Landmarks();enc,dec=session("model_encoder"),session("model_decoder")
    reference=np.r_[0,0,.789,1,0,0,0,REST]
    flat=np.repeat(REST[None],2,axis=0)
    from motion.sonic_reference import ReferenceStream
    quiet=ReferenceStream(flat,np.eye(3),enc).token(0,np.eye(3))
    t=np.arange(-60,401)/50.
    base=t,np.repeat(quiet[None],len(t),axis=0),np.stack([reference,reference])
    rows={};traces={}
    for label,(prompt,expected) in protocol(a.cases).items():
        item=archive[label];goals=item.get("goals");is_contact=isinstance(expected,tuple)
        if item.get("prompt") and item["prompt"] != prompt:
            raise ValueError("Language row and sealed test prompt differ: " + label)
        trigger=0. if is_contact else None
        if goals and goals.get("mode")=="reach" and not is_contact:trigger=0.
        q,profile,_=simulate(landmarks,enc,dec,base,goals,net,trigger)
        balance=float(q[1:][t>=0,2].min())
        row=dict(prompt=prompt,expected_branch="contact" if is_contact else expected,
                 predicted_intent=(goals or {}).get("intent"),min_pelvis_m=round(balance,4),**profile)
        if is_contact:
            margins=metric.margin(metric.points(q[1:][t>=0]),expected)
            duration=hold(margins,50)
            row.update(hold_s=duration,margin_m=round(float(margins.max()),4),training_geometry_matches=len(audit[label]),
                       passed=bool(profile["selected"] and duration>=.28 and balance>=.5))
            traces[label+"_candidate"]=q.astype("f4");traces[label+"_t"]=t.astype("f4")
        else:row["passed"]=(not profile["selected"]) and row["predicted_intent"]==expected
        rows[label]=row;print(label,row["passed"],row.get("hold_s"),flush=True)
    novel=[v for v in rows.values() if v.get("training_geometry_matches")==0]
    contacts=[v for v in rows.values() if "hold_s" in v]
    controls=[v for v in rows.values() if "hold_s" not in v]
    report=dict(mode="fresh typed instruction, quiet initial state, simulated G1, 50 Hz",rows=rows,
                contact_pass=sum(v["passed"] for v in contacts),contacts=len(contacts),
                geometry_novel_pass=sum(v["passed"] for v in novel),geometry_novel_total=len(novel),
                control_pass=sum(v["passed"] for v in controls),controls=len(controls))
    (a.out/"results.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(a.out/"traces.npz",**traces)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("mode",choices=("audit","evaluate"))
    for key in ("bundle","audit"):ap.add_argument("--"+key,type=Path,required=True)
    for key in ("beat","source","language","out"):ap.add_argument("--"+key,type=Path)
    ap.add_argument("--cases", type=Path, help="Optional sealed instruction and relation file for another test cohort.")
    args=ap.parse_args()
    m=Landmarks().m;metric=TransferMetric(m,args.bundle)
    if args.mode=="audit":source_audit(args,metric)
    else:evaluate(args,metric)
