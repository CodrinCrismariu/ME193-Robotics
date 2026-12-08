"""Replay disjoint continuous-motion source, speech-only and command-conditioning holdouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from head_display.proprioception import state
from head_display.trajectory import BLOCK, BLOCKS, TrajectoryPolicy
from sonic import ASSETS, G1Simulation, REST
from sonic_reference import reference_inputs


HZ = 50
HORIZON = 300
WARMUP = 55
KEY = mujoco.mjtState.mjSTATE_INTEGRATION
CONTEXT = None


def rank(text):
    return hashlib.sha256(("continuous-holdout-v1:"+text).encode()).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def session(name):
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(str(ASSETS/(name+".onnx")),options,providers=["CPUExecutionProvider"])


def setup(bundle):
    global CONTEXT
    robot=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    encoder,decoder=(session(key) for key in ("model_encoder","model_decoder"))
    policy=TrajectoryPolicy(bundle)
    hands=[robot.body(side+"_wrist_yaw_link").id for side in ("left","right")]
    feet=[robot.body(side+"_ankle_roll_link").id for side in ("left","right")]
    torso=robot.body("torso_link").id
    row=reference_inputs(REST[None],np.eye(3)[None],[0])
    neutral=encoder.run(["encoded_tokens"],{"obs_dict":row})[0][0]
    CONTEXT=robot,encoder,decoder,policy,hands,feet,torso,neutral


def data(path):
    with np.load(path,allow_pickle=False) as file:
        return dict(file)


def runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return list(zip(edges[::2],edges[1::2]))


def chosen_window(record,path):
    clip=data(path)
    size=len(clip["joints"])
    active=clip["active"].astype(bool)
    if size<120:
        raise ValueError(f"Source {path.name} meaningfully shorter than the replay horizon")
    if record["source"]=="Kimodo":
        first=max(0,int(clip["command_start"])-8)
        last=min(size,first+HORIZON,int(clip["command_stop"])+20)
        return first,last,None
    choices=[]
    width=min(HORIZON,size-50)
    for start in range(35,size-width,15):
        speech=active[start:start+width]
        quiet=[b-a for a,b in runs(~speech) if a>0 and b<len(speech) and 8<=b-a<=40]
        if speech.sum()>=100 and quiet:
            quality=(len(quiet),min(220,int(speech.sum())),rank(path.stem+f":{start}"))
            choices.append((quality,start))
    if not choices:
        for start in range(35,size-width,15):
            speech=active[start:start+width]
            choices.append(((0,int(speech.sum()),rank(path.stem+f":{start}")),start))
    if not choices:
        raise ValueError(f"No speech-bearing window for {path.name}")
    quality,first=max(choices)
    return first,first+width,dict(active_ticks=quality[1],short_quiet_runs=quality[0])


def select(directory):
    manifest=json.loads((directory/"manifest.json").read_text())
    test=[clip for clip in manifest["clips"] if clip["split"]=="test"]
    beat=[x for x in test if x["source"]=="BEAT2"]
    kimodo=[x for x in test if x["source"]=="Kimodo"]
    if len(beat)!=10 or len(kimodo)!=40:
        raise ValueError("Expected the fixed 10-recording BEAT2 / 40-clip Kimodo holdout")
    grouped={family:[r for r in kimodo if r["family"]==family] for family in {r["family"] for r in kimodo}}
    picks=[]
    for family,bucket in sorted(grouped.items()):
        # Choose different handed variants where present at the same source count.
        left=[r for r in bucket if "-left-" in r["id"]]
        right=[r for r in bucket if "-right-" in r["id"]]
        sides=([sorted(side,key=lambda r:rank(r["id"]))[0] for side in (left,right)]
               if left and right else sorted(bucket,key=lambda r:rank(r["id"]))[:2])
        picks.extend(sides)
    if len(picks)!=6:
        raise ValueError(f"Expected two each from three distinct teacher labels, got {len(picks)}")
    plans=[]
    for record in beat+picks:
        path=directory/record["file"]
        begin,end,quality=chosen_window(record,path)
        requested=set(record["family"].split("+"))
        other=[r for r in picks if requested.isdisjoint(r["family"].split("+"))]
        wrong=(sorted(other,key=lambda r:rank(record["id"]+" "+r["id"]))[0]
               if record["source"]=="Kimodo" else None)
        plans.append(dict(record=record,path=str(path),start=begin,stop=end,speech_selection=quality,
                          wrong_prompt=None if wrong is None else str(directory/wrong["file"]),
                          wrong_id=None if wrong is None else wrong["id"]))
    return plans


def source_step(sim,rows,rotation,index):
    _,encoder,*_=CONTEXT
    obs=rows[index:index+1].copy()
    horizon=np.minimum(index+5*np.arange(10),len(rotation)-1)
    obs[0,601:661]=(sim.orientation().T@rotation[horizon,:,:2]).reshape(60)
    token=encoder.run(["encoded_tokens"],{"obs_dict":obs})[0][0]
    sim.step(token)


def observe(sim):
    q,v=sim.data.qpos,sim.data.qvel
    return state(q[7:],v[6:],q[3:7],v[3:6])


def track_state(sim):
    robot=CONTEXT[0]
    saved=np.empty(mujoco.mj_stateSize(robot,KEY),dtype="f8")
    mujoco.mj_getState(robot,sim.data,saved,KEY)
    return saved,[x.copy() for x in sim.history],sim.last.copy()


def restore(snapshot):
    robot,_,decoder,*_=CONTEXT
    saved,history,last=snapshot
    sim=G1Simulation(robot,decoder)
    mujoco.mj_setState(robot,sim.data,saved,KEY)
    mujoco.mj_forward(robot,sim.data)
    sim.history=[x.copy() for x in history]
    sim.last=last.copy()
    return sim


def start_capture(clip,start,stop):
    robot,_,decoder,*_=CONTEXT
    pre=max(0,start-35)
    joints=clip["joints"][pre:min(len(clip["joints"]),stop+55)]
    rotation=Rotation.from_quat(clip["root_wxyz"][pre:pre+len(joints),[1,2,3,0]]).as_matrix()
    t=np.clip(np.arange(WARMUP)/(WARMUP*.76),0,1)
    ease=t**3*(10+t*(-15+6*t))
    warm=REST+(joints[0]-REST)*ease[:,None]
    warm_rot=Rotation.from_rotvec(ease[:,None]*Rotation.from_matrix(rotation[0]).as_rotvec()).as_matrix()
    joints=np.concatenate([warm,joints])
    rotation=np.concatenate([warm_rot,rotation])
    rows=reference_inputs(joints,rotation,np.arange(len(joints)))
    sim=G1Simulation(robot,decoder)
    offset=WARMUP+start-pre
    for i in range(offset):
        source_step(sim,rows,rotation,i)
    return track_state(sim),rows,rotation,offset


def measurement(sim):
    _,_,_,_,hands,feet,torso,_=CONTEXT
    R=sim.data.xmat[torso].reshape(3,3)
    chest=sim.data.xpos[torso]
    hand=sim.data.xpos[hands].copy()
    local=(hand-chest)@R
    return sim.data.qpos.copy(),hand,local,sim.data.xpos[feet].copy(),float(R[2,2])


def committed(clip,start):
    n=len(clip["joints"])
    ix=start+np.arange(BLOCKS)*BLOCK
    slabs=np.minimum(ix[:,None]+np.arange(BLOCK),n-1)
    speech=clip["features"][slabs[:,0]].astype("f4")
    active=clip["active"][slabs].max(1).astype("f4")
    cue=clip["event"].reshape(n)[slabs].max(1).astype("f4")
    missing=ix>=n
    speech[missing]=0
    active[missing]=0
    cue[missing]=0
    return speech,active,cue


def physical(trace,active):
    pose,hand,local,foot,up=(np.asarray(k) for k in zip(*trace))
    wrist=np.linalg.norm(np.diff(hand,axis=0),axis=-1).max(1)*HZ
    wrist_local=np.linalg.norm(np.diff(local,axis=0),axis=-1).max(1)*HZ
    step=np.rad2deg(np.abs(np.diff(pose[:,7:],axis=0))).max(1)
    quiet=[(a,b) for a,b in runs(~active) if a>0 and b<len(active) and 8<=b-a<=40]
    quiet_index=np.concatenate([np.arange(a,b) for a,b in quiet]) if quiet else np.empty(0,dtype=int)
    drift=[float(np.linalg.norm(foot[a:b+1,:,:2]-foot[a:a+1,:,:2],axis=-1).max()) for a,b in quiet]
    def mean(x):
        return float(np.mean(x)) if len(x) else None
    def percentile(x):
        return float(np.quantile(x,.95)) if len(x) else None
    return dict(active_frames=int(active.sum()),quiet_intervals=len(quiet),quiet_frames=len(quiet_index),
                voiced_wrist_world_mean_m_s=mean(wrist[active]),
                voiced_wrist_torso_mean_m_s=mean(wrist_local[active]),
                quiet_wrist_world_p95_m_s=percentile(wrist[quiet_index]),
                quiet_wrist_torso_p95_m_s=percentile(wrist_local[quiet_index]),
                quiet_foot_xy_drift_max_m=float(max(drift)) if drift else None,
                quiet_foot_xy_drift_mean_m=mean(drift),
                max_joint_step_deg=float(step.max()),min_pelvis_m=float(pose[:,2].min()),
                max_torso_tilt_deg=float(np.rad2deg(np.arccos(np.clip(up,-1,1))).max()),
                fell=bool(pose[:,2].min()<.48 or up.min()<.12)),pose


def branch(plan,clip,snapshot,source_rows,rots,offset,mode,instruction):
    sim=restore(snapshot)
    _,encoder,_,policy,*_=CONTEXT
    tracker=policy.start(encoder) if mode in ("text","zero","wrong") else None
    history=[measurement(sim)]
    refs=[]
    begin=int(clip.get("command_start",0))
    end=int(clip.get("command_stop",len(clip["joints"])))
    n=len(clip["joints"])
    ending=clip.get("ending",np.zeros(n,bool))
    command_epoch=np.flatnonzero(clip["event"].reshape(n)>0)
    cue_frame=int(command_epoch[0]) if len(command_epoch) else begin
    for i in range(plan["start"],plan["stop"]):
        if mode=="oracle":
            source_step(sim,source_rows,rots,offset+i-plan["start"])
        else:
            if mode=="native_hold":
                token=CONTEXT[-1]
            else:
                speech,active,cue=committed(clip,i)
                command=max(0,begin-56)<=i<end and not ending[i]
                prompt=instruction if command else np.zeros_like(instruction)
                progress=(i-cue_frame)/HZ if command and len(command_epoch) else 0.
                token=tracker.step(observe(sim),speech,prompt,active,bool(ending[i]),cue,
                                   support=None,progress=progress)
            refs.append(token.copy())
            sim.step(token)
        history.append(measurement(sim))
    metrics,pose=physical(history,clip["active"][plan["start"]:plan["stop"]].astype(bool))
    return metrics,pose,np.asarray(refs)


def compare(plan):
    clip=data(plan["path"])
    record=plan["record"]
    start,stop=plan["start"],plan["stop"]
    snapshot,rows,rots,offset=start_capture(clip,start,stop)
    shared=restore(snapshot)
    condition=observe(shared)
    if shared.data.qpos[2]<.50 or abs(condition[60])<.15:
        raise ValueError(f"{record['id']} shared replay prefix already unstable")
    snapshot_hash=hashlib.sha256(snapshot[0].tobytes()).hexdigest()
    actual_prompt=clip["prompt"]
    zero=np.zeros_like(actual_prompt)
    targets=clip["joints"][start:stop]
    modes={"oracle":zero,"text":actual_prompt,"native_hold":zero}
    if record["source"]=="Kimodo":
        wrong=data(plan["wrong_prompt"])["prompt"]
        similarity=float(actual_prompt@wrong/(np.linalg.norm(actual_prompt)*np.linalg.norm(wrong)))
        if np.array_equal(actual_prompt,wrong) or abs(similarity)>.999:
            raise ValueError("Wrong prompt must have an independent embedding")
        modes.pop("native_hold")
        modes.update(zero=zero,wrong=wrong)
    else:
        similarity=None
    results={}
    traces={}
    native={}
    for name,prompt in modes.items():
        m,q,refs=branch(plan,clip,snapshot,rows,rots,offset,name,prompt)
        results[name]=m
        traces[name]=q[1:,7:]
        native[name]=refs
    for name,target in traces.items():
        results[name]["joint_mae_to_source_rad"]=float(np.abs(target-targets).mean())
        results[name]["joint_mae_to_oracle_rad"]=float(np.abs(target-traces["oracle"]).mean())
        if name in ("zero","wrong"):
            results[name]["joint_change_vs_text_rad"]=float(np.abs(target-traces["text"]).mean())
            results[name]["native_frame_fraction_changed_vs_text"]=float(np.any(native["text"]!=native[name],axis=-1).mean())
    return dict(id=record["id"],family=record["family"],speaker=record["speaker"],source=record["source"],
                from_frame=start,to_frame=stop,tracks=results,source_initial_sha256=snapshot_hash,
                wrong_id=plan["wrong_id"],prompt_cosine=similarity)


def compress(rows):
    vals={}
    for mode in rows[0]["tracks"]:
        values=[r["tracks"][mode] for r in rows]
        method={}
        for key in values[0]:
            data=[m[key] for m in values if m[key] is not None]
            if data:
                method[key]=sum(data) if key=="fell" else dict(
                    n=len(data),mean=float(np.mean(data)),median=float(np.median(data)),max=float(np.max(data)))
        vals[mode]=method
    return vals


def run(a):
    if a.out.exists():
        raise FileExistsError(str(a.out))
    a.out.mkdir(parents=True)
    paths=select(a.data)
    manifest=dict(model_sha256=digest(a.bundle/"trajectory.onnx"),
                  dataset_manifest_sha256=digest(a.data/"manifest.json"),
                  assumptions=["Exact source features from aligned cached audio; no new synthesis",
                               "If the model accepts progress, use elapsed seconds relative to the stored weak aligned cue, identically across prompt arms",
                               "Native oracle/common prefixes driven by archived direct qpos",
                               "Unknown foot contact at inference encoded as .5/.5 for every student branch",
                               "Kimodo reference and paired TTS are generated, not a human gesture recording"],
                  pairing=[dict(id=p["record"]["id"],start=p["start"],stop=p["stop"],wrong=p["wrong_id"])
                           for p in paths])
    (a.out/"protocol.json").write_text(json.dumps(manifest,indent=2))
    with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(a.bundle,)) as pool:
        rows=[]
        for row in pool.map(compare,paths,chunksize=1):
            rows.append(row)
            print(row["id"],"paired",list(row["tracks"]),flush=True)
    groups={name:[r for r in rows if r["source"]==name] for name in ("BEAT2","Kimodo")}
    totals={name:compress(group) for name,group in groups.items()}
    teacher=groups["Kimodo"]
    tests={}
    for control in ("zero","wrong"):
        paired=[r["tracks"]["text"]["joint_mae_to_oracle_rad"]-r["tracks"][control]["joint_mae_to_oracle_rad"]
                for r in teacher]
        tests[control]=dict(correct_embedding_better=sum(d<0 for d in paired),
                            equal=sum(d==0 for d in paired),worse=sum(d>0 for d in paired),
                            per_clip_joint_mae_delta_rad=paired)
    summary=dict(**manifest,totals=totals,command_pairs=tests,rows=rows)
    (a.out/"metrics.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:summary[k] for k in ("totals","command_pairs")},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","bundle","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    run(p.parse_args())

