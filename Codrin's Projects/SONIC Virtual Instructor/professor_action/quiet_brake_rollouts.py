"""Paired quiet-braking rollouts with actual G1 palm and torso measurements."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from professor_action import quiet_rollouts as v1
from sonic import ASSETS, G1Simulation, REST
from sonic_reference import JOINT_ORDER


SUPPORTS=(0.,.5,1.)
ANALYTIC=("hold","settle")
BASES=("native_hold","native_slow_fade","old_decoder","v1")
NAMES=("body","previous","velocity","proposal","quiet_age","available")
CONTEXT=None
MIN_LONG=25
MAX_LONG=50


def features(body,support,limits):
    """Build the public native G1 reference input for an upright, zero-velocity pose."""
    q=np.array(body[0:29],dtype="f4",copy=True)
    q[:12]=REST[:12]+support*(q[:12]-REST[:12])
    q=np.clip(q,*limits.T)
    up=-np.asarray(body[58:61],dtype="f4")
    up/=max(np.linalg.norm(up),1e-6)
    first=np.array([1.,0,0],dtype="f4")-up[0]*up
    first/=max(np.linalg.norm(first),1e-6)
    second=np.cross(up,first)
    o=np.zeros((1,1762),dtype="f4")
    o[0,4:294]=np.tile(q[JOINT_ORDER],10)
    o[0,601:661]=np.tile(np.stack((first,second),axis=-1).flatten(),10)
    return o


def native_anchor(body,support):
    encoder,limits,*_=CONTEXT
    return v1.grid(encoder.run(["encoded_tokens"],{"obs_dict":features(body,support,limits)})[0][0])


def configure(old,reference,out,candidate):
    global CONTEXT
    rest=np.load(reference/"listening-rest.npy",allow_pickle=False)
    v1.init(old,rest,reference/"listening-stop.onnx")
    robot=v1.HOSTS[0]
    pals=[]
    for side in ("left","right"):
        mesh=robot.mesh(side+"_rubber_hand").id
        geom=np.flatnonzero((robot.geom_type==mujoco.mjtGeom.mjGEOM_MESH)&(robot.geom_dataid==mesh))[0]
        pals.append(int(geom))
    torso=robot.body("torso_link").id
    limits=robot.jnt_range[1:].astype("f4")+np.array([.005,-.005],dtype="f4")
    encoder=v1.session(ASSETS/"model_encoder.onnx")
    anchor=v1.session(out/"listening-anchor.onnx") if candidate else None
    student=v1.session(out/"listening-stop.onnx") if candidate else None
    CONTEXT=(encoder,limits,torso,pals,rest,anchor,student)


def kinematics(sim):
    _,_,torso,ids,*_=CONTEXT
    rotation=sim.data.xmat[torso].reshape(3,3).copy()
    origin=sim.data.xpos[torso]
    palms=(sim.data.geom_xpos[ids]-origin)@rotation
    return palms,rotation,sim.data.qpos[:3].copy(),sim.data.qvel[6:].copy()


def run_frames(sim,packets,trace):
    for token in packets:
        sim.step(token)
        trace.append(kinematics(sim))


def angle(a,b):
    rel=np.swapaxes(a,-1,-2)@b
    return np.rad2deg(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1)))


def physical(trace,initial,count):
    palms,rot,xyz,vel=(np.asarray(k) for k in zip(initial,*trace))
    dp=np.linalg.norm(np.diff(palms,axis=0),axis=-1).max(1)
    da=angle(rot[:-1],rot[1:])
    angular_accel=np.sqrt(np.mean(np.diff(vel,axis=0)**2,axis=1))
    first=min(count,24)
    late_start=min(count-1,75)
    has_late=count>=100
    after=xyz[1:]
    return dict(falls=bool(after[:,2].min()<.48 or np.max(abs(rot[:,2,2]-1))>.9),
                min_pelvis_m=float(after[:,2].min()),
                onset_palm_tick_peak_m=float(dp[:first].max()),
                onset_palm_displacement_m=float(np.max(np.linalg.norm(palms[1:first+1]-palms[0],axis=-1))),
                onset_torso_tick_peak_deg=float(da[:first].max()),
                onset_torso_excursion_deg=float(angle(np.broadcast_to(rot[0],rot[1:first+1].shape),
                                                     rot[1:first+1]).max()),
                late_palm_tick_peak_m=float(dp[late_start:count].max()) if has_late else None,
                late_torso_tick_peak_deg=float(da[late_start:count].max()) if has_late else None,
                late_joint_speed_rad_s=float(np.sqrt((vel[late_start+1:count+1]**2).mean())) if has_late else None,
                entry_joint_velocity_jump_rad_s=float(angular_accel[0]),
                restart_joint_velocity_jump_rad_s=float(angular_accel[count]) if len(dp)>count else None,
                restart_palm_tick_m=float(dp[count]) if len(dp)>count else None,
                drift_m=float(np.linalg.norm(xyz[count,:2]-xyz[0,:2])))


def objective(x):
    # Score SI-unit movement and balance with extra weight on quiet onset.
    restart=x["restart_joint_velocity_jump_rad_s"] or 0.
    late_palm=x["late_palm_tick_peak_m"] or 0.
    late_torso=x["late_torso_tick_peak_deg"] or 0.
    return (60*x["falls"]+3*x["onset_palm_displacement_m"]+12*x["onset_palm_tick_peak_m"]
            +.045*x["onset_torso_tick_peak_deg"]+.012*x["onset_torso_excursion_deg"]
            +.09*x["entry_joint_velocity_jump_rad_s"]+.14*restart 
            +12*late_palm+.06*late_torso+.6*x["drift_m"])


def signature(row):
    return hashlib.sha256(("quiet-brake-v2:"+row["case"]).encode()).hexdigest()


def freeze(source,reference,out):
    original=json.loads((reference/"transition-protocol.json").read_text())
    base=original["cases"]
    cases=[]
    for domain in ("BEAT2","Kimodo"):
        for split in ("train","development","test"):
            domain_rows=[r for r in base if r["domain"]==domain and r["split"]==split]
            domain_rows=sorted(domain_rows,key=signature)
            limit={"train":60,"development":24,"test":1000}[split]
            for row in domain_rows[:limit]:
                cases.append(dict(**row,scenario="original"))
    # Split the longer after-speech tests by the same official speaker/family rules.
    long_counts=Counter()
    for f in sorted((source/"beat50").glob("*.npz")):
        with np.load(f,allow_pickle=False) as packed:
            speaker=str(packed["speaker"])
            split=("test" if str(packed["split"])!="train" else
                  "development" if speaker in original["beat_development_speakers"] else "train")
        fsq,voiced=v1.load_source(dict(path=str(f)))
        b=np.flatnonzero(np.diff(np.r_[False,~voiced,False].astype(int)))
        runs=[(int(i),int(j)) for i,j in b.reshape(-1,2)
              if j-i>=MIN_LONG and i>=10 and sum(voiced[max(0,i-6):i])>=2]
        for start,end in runs:
            case=dict(case=f.stem+f":long:{start}",path=str(f),pre=max(0,start-20),start=start,
                      end=min(end,start+MAX_LONG),suffix=min(end+8,len(voiced)) if end<=start+MAX_LONG else start+MAX_LONG,
                      domain="BEAT2",split=split,group=speaker,synthetic=False,scenario="captured_long")
            cases.append(case)
            long_counts[split]+=1
    # Extend from a real BEAT2 prefix for 3.2s, independently of the corpus's pause length.
    for domain in ("BEAT2","Kimodo"):
        for split in ("train","development","test"):
            chosen={}
            for row in sorted([r for r in base if r["domain"]==domain and r["split"]==split],key=signature):
                chosen.setdefault(row["path"],row)
            cap={"train":34,"development":16,"test":38}[split]
            for row in list(chosen.values())[:cap]:
                longer=dict(row,case=row["case"]+":extended",end=row["start"]+40,
                            suffix=row["start"],synthetic=True,scenario="extended_after_speech")
                cases.append(longer)
    file=dict(supports=SUPPORTS,analytic_modes=ANALYTIC,protocol_source_sha256=hashlib.sha256(
        (reference/"transition-protocol.json").read_bytes()).hexdigest(),first_window_s=.48,late_window_start_s=1.5,
        quiet_duration_s=[2.,4.],split_rules={k:v for k,v in original.items() if k!="cases"},
        cases=cases,captured_long_counts=dict(long_counts))
    (out/"protocol.json").write_text(json.dumps(file,indent=2))
    print("Frozen cases",dict(Counter((r["split"],r["scenario"]) for r in cases)),flush=True)
    return cases


def packets(method,body,previous,velocity,age,anchor):
    rest=CONTEXT[4]
    if method=="candidate":
        session=CONTEXT[6]
        inputs=build(body,previous,velocity,age,anchor)
        return session.run(["frames"],inputs)[0][0],inputs,None
    if method in BASES:
        if method=="v1":
            method="candidate"
        frames,_=v1.packet(method,body,np.stack((previous-velocity,previous)),age,np.repeat(rest[None],4,0))
        return frames,None,None
    strength=(1. if method=="hold" else np.clip(1-(age-.48)/1.28,0,1))
    goal=rest+strength*(anchor-rest)
    delta=goal-previous
    steps=np.arange(1,5,dtype="f4")[:,None]*.0625
    refs=v1.grid(previous+np.clip(delta,-steps,steps))
    return refs,build(body,previous,velocity,age,anchor),np.float32(strength)


def build(body,previous,velocity,age,anchor):
    return dict(body=body[None],previous=previous[None],velocity=velocity[None],
                proposal=np.repeat(anchor[None,None],4,axis=1),
                quiet_age=np.array([[age]],dtype="f4"),available=np.ones((1,1),dtype="f4"))


def branch(saved,first,previous,quiet_count,suffix,anchor,method):
    sim=v1.resume(saved)
    history=previous[-2:]
    trace,examples=[],[]
    for index in range(quiet_count):
        frames,data,strength=packets(method,v1.measured(sim),history[-1],history[-1]-history[-2],index*.08,anchor)
        run_frames(sim,frames,trace)
        history=frames[-2:]
        if strength is not None:
            examples.append((data,frames,strength))
    run_frames(sim,suffix,trace)
    return physical(trace,first,quiet_count*4),examples


def preface(case):
    frames,voiced=v1.load_source(case)
    start,end=case["start"],case["end"]
    previous=frames[case["pre"]:start].reshape(-1,64)
    sim=G1Simulation(*v1.HOSTS[:2])
    v1.advance(sim,np.tile(v1.HOSTS[4],(14,1)))
    v1.advance(sim,previous)
    body=v1.measured(sim)
    if sim.data.qpos[2]<.52 or np.linalg.norm(body[58:60])>.82:
        return None
    if case["scenario"]=="extended_after_speech":
        suffix=np.empty((0,64),dtype="f4")
    elif case["synthetic"]:
        suffix=frames[start:case["suffix"]].reshape(-1,64)
    else:
        suffix=frames[end:case["suffix"]]
        if len(suffix):
            next_quiet=np.flatnonzero(~voiced[end:case["suffix"]])
            if len(next_quiet):
                suffix=suffix[:next_quiet[0]]
        suffix=suffix.reshape(-1,64)
    return v1.snapshot(sim),kinematics(sim),previous,end-start,suffix,body


def measure(case):
    example=preface(case)
    if example is None:
        return dict(row=case,skipped=True)
    saved,initial,previous,quiet_count,suffix,body=example
    results={}
    labels={}
    for method in BASES:
        results[method],_=branch(saved,initial,previous,quiet_count,suffix,None,method)
    for support in SUPPORTS:
        anchor=native_anchor(body,support)
        for variant in ANALYTIC:
            key=f"{support:g}/{variant}"
            results[key],labels[key]=branch(saved,initial,previous,quiet_count,suffix,anchor,variant)
    error=None
    if CONTEXT[5] is not None:
        session=CONTEXT[5]
        format=CONTEXT[7]
        expected=native_anchor(body,format)
        anchor=session.run(["anchor"],{"body":body[None]})[0][0]
        error=float(np.abs(anchor-expected).max())
        results["candidate"],_=branch(saved,initial,previous,quiet_count,suffix,anchor,"candidate")
    return dict(row=case,scores=results,teacher=labels if CONTEXT[5] is None else None,
                anchor_native_error=error,
                suffix_sha256=hashlib.sha256(suffix.tobytes()).hexdigest(),
                prefix_sha256=hashlib.sha256(previous.tobytes()).hexdigest())


def configure_heldout(old,reference,out):
    global CONTEXT
    configure(old,reference,out,True)
    config=json.loads((out/"anchor-config.json").read_text())
    CONTEXT=(*CONTEXT,float(config["support_blend"]))


def run_collect(args):
    args.out.mkdir(parents=True,exist_ok=False)
    cases=freeze(args.source,args.reference,args.out)
    wanted=[x for x in cases if x["split"]!="test"]
    rows=[]
    with ProcessPoolExecutor(args.workers,initializer=configure,
                             initargs=(args.old,args.reference,args.out,False)) as pool:
        for index,result in enumerate(pool.map(measure,wanted,chunksize=1),1):
            rows.append(result)
            if index%35==0:
                print("Physical cases",index,len(wanted),flush=True)
    valid=[r for r in rows if not r.get("skipped")]
    dev=[r for r in valid if r["row"]["split"]=="development"]
    support_scores={}
    for support in SUPPORTS:
        scores=[min(objective(r["scores"][f"{support:g}/{variant}"]) for variant in ANALYTIC) for r in dev]
        support_scores[support]=float(np.mean(scores))
    support=min(support_scores,key=support_scores.get)
    export_config=dict(support_blend=support,support_development_objective=support_scores,
                        support_selection_cases=len(dev))
    (args.out/"anchor-config.json").write_text(json.dumps(export_config,indent=2))
    sources={"train":[],"development":[]}
    counter=Counter()
    for result in rows:
        data=result.pop("teacher",None)
        if data is None:
            continue
        keys=[f"{support:g}/{name}" for name in ANALYTIC]
        best=min(keys,key=lambda key:objective(result["scores"][key]))
        # Allow immediate canonical slow fade as an independently measured target.
        rest_control="native_slow_fade"
        rest_favored=objective(result["scores"][rest_control])<objective(result["scores"][best])
        if rest_favored:
            counter[rest_control]+=1
            # Re-label the certified analytic branch's first history with a monotone canonical fade.
            # Subsequent examples on this branch would have an incorrect measured state.
            feature=data[best][0][0]
            rest=np.load(args.reference/"listening-rest.npy",allow_pickle=False)
            prev=feature["previous"][0]
            distance=np.arange(1,5,dtype="f4")[:,None]*.0625
            frames=v1.grid(prev+np.clip(rest-prev,-distance,distance))
            values=[(feature,frames,np.float32(0))]
        else:
            counter[best]+=1
            values=data[best]
        chosen=rest_control if rest_favored else best
        if not result["scores"][chosen]["falls"]:
            sources[result["row"]["split"]].extend(values)
    for split,examples in sources.items():
        if len(examples)<50:
            raise ValueError("Too few admissible quiet supervision examples")
        arrays={name:np.concatenate([d[name] for d,_,_ in examples]) for name in NAMES}
        arrays["target"]=np.stack([ref for _,ref,_ in examples])
        arrays["hold"]=np.array([a for _,_,a in examples],dtype="f4")
        np.savez_compressed(args.out/f"transitions-{split}.npz",**arrays)
    (args.out/"teacher-metrics.json").write_text(json.dumps(rows,indent=2))
    print("Anchor",export_config,"selected targets",dict(counter),
          "packets",{k:len(v) for k,v in sources.items()},flush=True)


def run_evaluate(args):
    protocol=json.loads((args.out/"protocol.json").read_text())
    cases=[r for r in protocol["cases"] if r["split"]=="test"]
    with ProcessPoolExecutor(args.workers,initializer=configure_heldout,
                             initargs=(args.old,args.reference,args.out)) as pool:
        rows=list(pool.map(measure,cases,chunksize=1))
    eligible=[r for r in rows if not r.get("skipped")]
    strata={}
    for group in ("all","BEAT2","Kimodo","captured_long","extended_after_speech","original"):
        selected=[r for r in eligible if group in ("all",r["row"]["domain"],r["row"]["scenario"])]
        if not selected:
            continue
        metrics={}
        for key in sorted(selected[0]["scores"]):
            values=[r["scores"][key] for r in selected]
            means={}
            for stat in values[0]:
                measurements=[v[stat] for v in values if v[stat] is not None]
                means[stat]=None if not measurements else (
                    sum(measurements) if stat=="falls" else float(np.mean(measurements)))
            means["objective"]=float(np.mean([objective(v) for v in values]))
            means["cases"]=len(values)
            metrics[key]=means
        strata[group]=metrics
    paired={}
    for method in BASES+tuple(f"{s:g}/{v}" for s in SUPPORTS for v in ANALYTIC):
        differences=[objective(r["scores"]["candidate"])-objective(r["scores"][method]) for r in eligible]
        paired[method]=dict(better=sum(v<0 for v in differences),identical=sum(v==0 for v in differences),
                            worse=sum(v>0 for v in differences),mean_delta=float(np.mean(differences)))
    details=dict(total=len(cases),valid=len(eligible),prefix_skips=len(cases)-len(eligible),
                 max_anchor_native_error=max(r["anchor_native_error"] for r in eligible),
                 strata=strata,paired_objective=paired,rows=rows)
    (args.out/"heldout-physics.json").write_text(json.dumps(details,indent=2))
    summary={k:v for k,v in details.items() if k!="rows"}
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("old","reference","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--stage",choices=("collect","evaluate"),required=True)
    p.add_argument("--workers",type=int,default=7)
    args=p.parse_args()
    (run_collect if args.stage=="collect" else run_evaluate)(args)

