"""Paired offline physics reproduction from retained audio-clock and SONIC packet traces."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from head_display.spatial_action import SpatialAction
from head_display.spatial_reach import SpatialReach
from professor_action.novel_eval import Landmarks, pose_margins
from motion.sonic import G1Simulation, session


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_input(board, protocol, destination):
    """Preserve the actual 50 Hz input clock and motor history around each spoken turn."""
    spec=read(protocol)
    timings={x["label"]:x for x in read(board/"timings.json")}
    labels=[f"{family}-{i+1}" for family,item in spec["families"].items() for i in range(len(item["prompts"]))]
    out={}
    with np.load(board/"continuous-live.npz",allow_pickle=False) as source:
        epoch,tokens,qpos=source["epochs"],source["tokens"],source["poses"]
        for label in labels:
            slots=timings[label]["browser"]
            start,end=slots[0]["epoch"],slots[-1]["epoch"]+slots[-1]["seconds"]+2
            a,b=np.searchsorted(epoch,[start-1.5,end])
            if a<1 or b>len(tokens) or b<=a:
                raise ValueError("Incomplete saved timeline for "+label)
            out[label+"_t"]=(epoch[a:b]-start).astype("f4")
            out[label+"_z"]=tokens[a:b]
            out[label+"_initial"]=qpos[a-1:a+1]
            out[label+"_measured"]=qpos[a:b+1].astype("f4")
    out["labels"]=np.array(labels)
    np.savez_compressed(destination,**out)


def simulate(geom,encoder,decoder,base,goals,model,trigger):
    t,original,initial=base
    sim=G1Simulation(geom.m,decoder)
    sim.data.qpos[:]=initial[1]
    mujoco.mj_differentiatePos(geom.m,sim.data.qvel,.02,*initial)
    mujoco.mj_forward(geom.m,sim.data)
    state=sim.data; poses=[state.qpos.copy()]
    overlay=SpatialAction(model,encoder,goals,trigger)
    target_pose=None
    for when,base_token in zip(t,original):
        R=sim.orientation()
        token=overlay.step(when,base_token,state.qpos[7:],state.qvel[6:],R)
        if target_pose is None and overlay.target is not None:
            target_pose=np.r_[state.qpos[:7],overlay.target]
        sim.step(token,R);poses.append(state.qpos.copy())
    return np.asarray(poses),overlay.metrics(),target_pose


def quality(landmarks,q,time,kind):
    mask=time>=0
    window=q[1:][mask]
    res=pose_margins(np.array([landmarks.features(p) for p in window]))[kind]
    indices=np.flatnonzero(res>=0)
    runs=np.split(indices,np.flatnonzero(np.diff(indices)!=1)+1)
    hold=max(map(len,runs),default=0)/50
    joint_step=np.rad2deg(np.abs(np.diff(window[:,7:],axis=0)))
    return dict(hold_s=round(hold,3),geometry_pass=hold>=.28,min_pelvis_m=round(float(window[:,2].min()),3),
                max_margin_m=round(float(res.max()),4),max_joint_step_deg=round(float(joint_step.max()),2))


def evaluate(args):
    args.out.mkdir(parents=True,exist_ok=True)
    speech=read(args.triggers) if args.triggers else None
    language=read(args.language)
    rows=language["rows"]
    if isinstance(rows,list):rows={x["label"]:x for x in rows}
    net=SpatialReach(args.bundle);geom=Landmarks()
    encoder,decoder=session("model_encoder"),session("model_decoder")
    results={};trace={}
    with np.load(args.inputs,allow_pickle=False) as data:
        for label in data["labels"].tolist():
            t,z,initial=(data[label+k] for k in ("_t","_z","_initial"))
            base=t,z,initial
            goals=rows[label].get("goals");entry=rows[label]
            if speech is None:
                trigger=0.0
            else:
                trigger=speech["rows"][label].get("cue_start_s")
                if trigger is not None and (not np.isfinite(trigger) or trigger<0 or trigger>t[-1]):
                    raise ValueError("Invalid speech time for "+label)
            record,_,_=simulate(geom,encoder,decoder,base,None,net,None)
            q,profile,desired=simulate(geom,encoder,decoder,base,goals,net,trigger)
            key=label.split("-")[0]
            actual=data[label+"_measured"]
            paired=quality(geom,record,t,key); candidate=quality(geom,q,t,key)
            results[label]=dict(prompt=entry.get("prompt"),language_goals=goals,language_error=entry.get("error"),
                                historical=quality(geom,actual,t,key),replayed=paired,candidate=candidate,
                                reference_target_margin_m=None if desired is None else round(geom.margin(key,desired),4),
                                replay_joint_mae_deg=round(float(np.rad2deg(np.abs(actual[1:,7:]-record[1:,7:])).mean()),2),
                                **profile)
            trace[label+"_baseline"]=record.astype("f4");trace[label+"_candidate"]=q.astype("f4")
            trace[label+"_t"]=t
            print(label,paired["hold_s"],candidate["hold_s"],profile.get("rejected",""),flush=True)
    report=dict(scope="Offline G1 physics, with identical incoming board packet history before the spatial intervention.",
                clock="recorded response playback" if speech else "command-only isolation, onset at response sample zero",
                trajectories=results, baseline_pass=sum(v["replayed"]["geometry_pass"] for v in results.values()),
                candidate_pass=sum(v["candidate"]["geometry_pass"] for v in results.values()),
                balanced_pass=sum(v["candidate"]["geometry_pass"] and v["candidate"]["min_pelvis_m"]>=.5 for v in results.values()),
                total=len(results))
    (args.out/"results.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(args.out/"traces.npz",**trace)
    print(report["baseline_pass"],report["candidate_pass"],report["balanced_pass"],"/",len(results),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    q=sub.add_parser("archive-input");q.add_argument("board",type=Path);q.add_argument("protocol",type=Path);q.add_argument("destination",type=Path)
    q=sub.add_parser("evaluate")
    for field in ("inputs","language","bundle","out"):q.add_argument("--"+field,type=Path,required=True)
    q.add_argument("--triggers",type=Path)
    a=p.parse_args()
    if a.op=="archive-input":write_input(a.board,a.protocol,a.destination)
    else:evaluate(a)
