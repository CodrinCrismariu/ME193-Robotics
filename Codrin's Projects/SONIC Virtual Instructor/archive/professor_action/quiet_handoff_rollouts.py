"""Collect and score bounded native REST handoffs under paired SONIC physics."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from professor_action import quiet_brake_rollouts as brake
from professor_action import quiet_rollouts as original


DURATIONS=(0.,.48,.72,.96,1.2,1.44)
EARLY=.24
SLEW=.0625
DELTA=.02
MAX_END=2.08
CONTEXT=None


def analytic(previous,anchor,rest,age,seconds):
    """Quantized native path with a continuous, monotone canonical handoff."""
    emitted=[]
    for j in range(1,5):
        t=age+j*DELTA
        phase=np.clip((t-EARLY)/max(.08,seconds-EARLY),0,1)
        envelope=0. if seconds==0 else 1-phase**2*(3-2*phase)
        desired=rest+envelope*(anchor-rest)-previous
        towards=rest-previous
        if t>EARLY or seconds==0:
            desired=np.clip(desired,np.minimum(towards,0),np.maximum(towards,0))
        previous=original.grid(previous+np.clip(desired,-SLEW,SLEW))
        emitted.append(previous)
    return np.stack(emitted)


def configure(old,reference,out,selected):
    global CONTEXT
    brake.configure_heldout(old,reference.parent/"listening-stop-v1",reference)
    robot=original.HOSTS[0]
    foot=tuple(robot.body(side+"_ankle_roll_link").id for side in ("left","right"))
    selector=original.session(out/"listening-handoff.onnx") if selected else None
    stop=original.session(out/"listening-stop.onnx") if selected else None
    fixed=json.loads((out/"protocol.json").read_text()).get("fixed_seconds") if selected else None
    CONTEXT=(foot,selector,stop,fixed)


def motion(sim):
    foot=CONTEXT[0]
    palms,r,xyz,vel=brake.kinematics(sim)
    return palms,r,xyz,vel,sim.data.xpos[list(foot)].copy(),sim.data.qpos[7:].copy()


def run_frames(sim,frames,trace):
    for token in frames:
        sim.step(token)
        trace.append(motion(sim))


def score(trace,start,count,canonical_tick):
    base=brake.physical([t[:4] for t in trace],start[:4],count)
    palms,_,_,_,feet,q=(np.asarray(v) for v in zip(start,*trace))
    p=np.linalg.norm(np.diff(palms,axis=0),axis=2).max(1)/DELTA
    f=np.linalg.norm(np.diff(feet,axis=0),axis=2).max(1)/DELTA
    j=np.rad2deg(np.abs(np.diff(q,axis=0))).max(1)
    for stage,a,b in (("early",0,24),("middle",24,50),("late",100,count)):
        duration=min(b,count)
        for name,series in (("palm_peak_m_s",p),("foot_peak_m_s",f),("joint_peak_deg_tick",j)):
            values=series[a:duration]
            base[stage+"_"+name]=float(values.max()) if len(values) else None
    base["canonical_tick"]=canonical_tick
    return base


def objective(m):
    # Late physical motion above 0.10 m/s matters more than a cosmetic onset improvement.
    late=max(m["late_palm_peak_m_s"] or 0.,m["late_foot_peak_m_s"] or 0.)
    mid=max(m["middle_palm_peak_m_s"] or 0.,m["middle_foot_peak_m_s"] or 0.)
    return float(brake.objective(m)+.09*m["early_joint_peak_deg_tick"]
                 +.14*mid+1.4*max(0,late-.10))


def branch(saved,start,pre,anchor,quiet,suffix,choice,handoff=None):
    sim=original.resume(saved)
    pre_tokens=pre[-2:]
    trace=[]
    rest=brake.CONTEXT[4]
    canonical=None
    for i in range(quiet):
        body=original.measured(sim)
        previous,velocity=pre_tokens[-1],pre_tokens[-1]-pre_tokens[-2]
        if isinstance(choice,float):
            frames=analytic(previous,anchor,rest,i*.08,choice)
        elif choice in ("selected","fixed"):
            seconds=CONTEXT[3] if choice=="fixed" else float(handoff)
            values=brake.build(body,previous,velocity,i*.08,anchor)
            values["handoff"]=np.array([[seconds]],dtype="f4")
            frames=CONTEXT[2].run(["frames"],values)[0][0]
        else:
            frames,_,_=brake.packets("candidate" if choice=="v2" else choice,body,previous,velocity,i*.08,anchor)
        for index,token in enumerate(frames,1):
            tick=i*4+index
            settled=bool(np.array_equal(token,rest))
            if (isinstance(choice,float) or choice in ("selected","fixed")) and tick*DELTA>=MAX_END-1e-6 and not settled:
                raise ValueError("The generated native references did not converge within the bound")
            if settled:
                if canonical is None:
                    canonical=tick
            else:
                canonical=None
        run_frames(sim,frames,trace)
        pre_tokens=frames[-2:]
    run_frames(sim,suffix,trace)
    return score(trace,start,quiet*4,canonical)


def trials(record):
    duration=None
    prepared=brake.preface(record)
    if prepared is None:
        return dict(row=record,skipped=True)
    saved,_,prefix,quiet,suffix,body=prepared
    start=motion(original.resume(saved))
    anchor=brake.CONTEXT[5].run(["anchor"],{"body":body[None]})[0][0]
    prev=prefix[-1]
    velocity=prev-prefix[-2]
    data=dict(body=body.tolist(),previous=prev.tolist(),velocity=velocity.tolist())
    scores={}
    for seconds in DURATIONS:
        scores[str(seconds)]=branch(saved,start,prefix,anchor,quiet,suffix,seconds)
    if CONTEXT[1] is not None:
        duration=CONTEXT[1].run(["handoff"],{k:np.array([v],dtype="f4") for k,v in data.items()})[0][0,0]
        for name in ("v1","v2","old_decoder","hold","settle","fixed","selected"):
            scores[name]=branch(saved,start,prefix,anchor,quiet,suffix,name,duration)
    return dict(row=record,scores=scores,onset=data,
                duration=float(duration) if duration is not None else None,
                suffix_sha256=hashlib.sha256(suffix.tobytes()).hexdigest())


def freeze(reference,out):
    prior=json.loads((reference/"protocol.json").read_text())
    key=lambda row:hashlib.sha256(("quiet-handoff-v3:"+row["case"]).encode()).hexdigest()
    counts={"train":31,"development":22,"test":1000}
    selected=[]
    for split in counts:
        for domain in ("BEAT2","Kimodo"):
            for scenario in ("original","captured_long","extended_after_speech"):
                rows=[r for r in prior["cases"] if (r["split"],r["domain"],r["scenario"])==(split,domain,scenario)]
                rows=sorted(rows,key=key)
                selected.extend(rows[:counts[split]])
    config=dict(cases=selected,durations=DURATIONS,anchor_sha256=hashlib.sha256(
        (reference/"listening-anchor.onnx").read_bytes()).hexdigest(),
        first_fade_s=EARLY,terminal_bound_s=MAX_END,late_from_s=2.,max_native_token_step=SLEW,
        source_protocol_sha256=hashlib.sha256((reference/"protocol.json").read_bytes()).hexdigest())
    (out/"protocol.json").write_text(json.dumps(config,indent=2))
    print("Frozen cases",dict(Counter((x["split"],x["scenario"]) for x in selected)),flush=True)
    return config


def collect(args):
    args.out.mkdir(parents=True,exist_ok=False)
    config=freeze(args.reference,args.out)
    rows=[row for row in config["cases"] if row["split"]!="test"]
    results=[]
    with ProcessPoolExecutor(args.workers,initializer=configure,
                             initargs=(args.old,args.reference,args.out,False)) as executor:
        for i,res in enumerate(executor.map(trials,rows,chunksize=1),1):
            results.append(res)
            if i%35==0:
                print("Handoff cases",i,len(rows),flush=True)
    vals={split:[r for r in results if r["row"]["split"]==split and "scores" in r]
          for split in ("train","development")}
    aggregate={str(t):float(np.mean([objective(r["scores"][str(t)]) for r in vals["development"]])) for t in DURATIONS}
    fixed=min(aggregate,key=aggregate.get)
    config.update(fixed_seconds=float(fixed),fixed_development_objectives=aggregate)
    (args.out/"protocol.json").write_text(json.dumps(config,indent=2))
    for split,rows in vals.items():
        values={name:np.stack([r["onset"][name] for r in rows]).astype("f4")
                for name in ("body","previous","velocity")}
        values["cost"]=np.array([[objective(r["scores"][str(t)]) for t in DURATIONS] for r in rows],dtype="f4")
        np.savez_compressed(args.out/f"select-{split}.npz",**values)
    (args.out/"teacher.json").write_text(json.dumps(results,indent=2))
    print("Fixed on independent dev",fixed,aggregate,"case counts",{k:len(v) for k,v in vals.items()},flush=True)


def evaluate(args):
    config=json.loads((args.out/"protocol.json").read_text())
    cases=[r for r in config["cases"] if r["split"]=="test"]
    with ProcessPoolExecutor(args.workers,initializer=configure,
                             initargs=(args.old,args.reference,args.out,True)) as executor:
        rows=list(executor.map(trials,cases,chunksize=1))
    results=[r for r in rows if "scores" in r]
    groups={}
    for group in ("all","BEAT2","Kimodo","captured_long","extended_after_speech"):
        selected=[r for r in results if group in ("all",r["row"]["domain"],r["row"]["scenario"])]
        if not selected:
            continue
        comparisons={}
        for key in selected[0]["scores"]:
            vals=[r["scores"][key] for r in selected]
            metrics={}
            for metric in vals[0]:
                nums=[x[metric] for x in vals if x[metric] is not None]
                if metric=="falls":
                    metrics[metric]=sum(nums)
                elif nums:
                    metrics[metric]=dict(n=len(nums),mean=float(np.mean(nums)),p95=float(np.quantile(nums,.95)),
                                         maximum=float(np.max(nums)))
            metrics["objective"]=float(np.mean([objective(x) for x in vals]))
            comparisons[key]=metrics
        groups[group]=comparisons
    data=dict(total=len(cases),valid=len(results),fixed_seconds=config["fixed_seconds"],strata=groups,
              selected_durations=dict(Counter(r["duration"] for r in results)),rows=rows)
    (args.out/"heldout-physics.json").write_text(json.dumps(data,indent=2))
    compact={k:v for k,v in data.items() if k not in ("strata","rows")}
    compact["all_objectives"]={k:v["objective"] for k,v in groups["all"].items()}
    print(json.dumps(compact,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("old","reference","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--stage",choices=("collect","evaluate"),required=True)
    args=p.parse_args()
    (collect if args.stage=="collect" else evaluate)(args)

