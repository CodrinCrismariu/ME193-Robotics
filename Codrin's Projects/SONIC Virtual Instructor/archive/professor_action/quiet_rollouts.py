"""Closed-loop steady standing and quiet-transition supervision for the native G1 SONIC policy."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from head_display.proprioception import state
from sonic import ASSETS, G1Simulation, reserve_stance


BLOCK_SECONDS = .08
ZERO = np.zeros(64,dtype="f4")
INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
HOSTS = None
METHODS = ("raw","old_listening","old_decoder","native_hold","native_fade","native_slow_fade")
TEACHERS = ("native_hold","native_fade","native_slow_fade","native_damped")
CANONICAL = {"lean","trace","handshake","high_five","bow"}


def grid(values):
    return np.clip(np.rint(np.asarray(values)*16),-16,15).astype("f4")/16


def session(path):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])


def init(old,rest,candidate=None):
    global HOSTS
    robot=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    old_model=session(old/"state-decoder.onnx")
    listening=grid(np.load(old/"listening.npy",allow_pickle=False))
    if listening.shape!=(4,64):
        raise ValueError("Unexpected old listening packet")
    rest=np.asarray(rest,dtype="f4")
    HOSTS=(robot,session(ASSETS/"model_decoder.onnx"),old_model,listening,
           np.repeat(rest[None],4,axis=0),session(candidate) if candidate else None)


def measured(sim):
    q=sim.data.qpos
    v=sim.data.qvel
    return state(q[7:],v[6:],q[3:7],v[3:6])


def snapshot(sim):
    x=np.empty(mujoco.mj_stateSize(sim.model,INTEGRATION),dtype="f8")
    mujoco.mj_getState(sim.model,sim.data,x,INTEGRATION)
    return x,[h.copy() for h in sim.history],sim.last.copy()


def resume(saved):
    model,decoder,*_=HOSTS
    x,hist,last=saved
    sim=G1Simulation(model,decoder)
    mujoco.mj_setState(model,sim.data,x,INTEGRATION)
    mujoco.mj_forward(model,sim.data)
    sim.history=[h.copy() for h in hist]
    sim.last=last.copy()
    return sim


def packet(method,body,history,age,raw):
    _,_,old,listening,rest,candidate=HOSTS
    previous=history[-1] if len(history) else rest[0]
    velocity=previous-history[-2] if len(history)>1 else ZERO
    available=np.array([[float(len(history)>0)]],dtype="f4")
    features=dict(body=body[None],previous=previous[None],velocity=velocity[None],
                  proposal=rest[None],quiet_age=np.array([[age]],dtype="f4"),available=available)
    if method=="raw":
        return raw,features
    if method=="old_listening":
        return listening,features
    if method=="old_decoder":
        inputs=dict(features,proposal=listening[None],quiet=np.ones((1,1),dtype="f4"))
        inputs.pop("quiet_age")
        return grid(old.run(["frames"],inputs)[0][0]),features
    if method=="native_hold":
        return rest,features
    if method=="candidate":
        return grid(candidate.run(["frames"],features)[0][0]),features
    # Maintain the last emitted native packet as the interpolation origin.
    gap=rest[0]-previous
    if method=="native_fade":
        bound=.125
    elif method=="native_slow_fade":
        bound=.0625
    elif method=="native_damped":
        speed=float(np.sqrt(np.mean(body[29:58]**2)))
        bound=.0625 if age<.24 and speed>.65 else .125
    else:
        raise ValueError(method)
    steps=np.arange(1,5,dtype="f4")[:,None]
    return grid(previous+np.clip(gap,-bound*steps,bound*steps)),features


def advance(sim,tokens,trace=None):
    for token in tokens:
        sim.step(token)
        if trace is not None:
            q=sim.data.qpos
            v=sim.data.qvel
            trace.append(np.r_[q[:3],measured(sim)[58:61],v[6:]])


def scores(trace,last,pre_velocity=None):
    # Velocity and displacement are measured after each native 20 ms controller step.
    x=np.array(trace)
    quiet=x[:last]
    lin=quiet[:,:3]
    tilt=np.linalg.norm(quiet[:,3:5],axis=1)
    speeds=np.sqrt(np.mean(quiet[:,6:]**2,axis=1))
    onset=x[last:min(last+10,len(x)),6:]
    boundary=onset[0]-quiet[-1,6:] if len(onset) else np.zeros(29)
    accel=np.sqrt(np.mean(np.diff(quiet[:,6:],axis=0)**2,axis=1))*50
    start_delta=quiet[0,6:]-pre_velocity if pre_velocity is not None else np.zeros(29)
    return dict(fall=bool(lin[:,2].min()<.48 or np.max(tilt)>.88),
                min_pelvis_m=float(lin[:,2].min()),
                planar_drift_m=float(np.linalg.norm(lin[-1,:2]-lin[0,:2])),
                final_speed_rad_s=float(np.mean(speeds[-min(15,last):])),
                mean_speed_rad_s=float(speeds.mean()),
                max_tilt_sine=float(tilt.max()),
                quiet_accel_rms_rad_s2=float(accel.mean()) if len(accel) else 0.,
                stop_jump_rad_s=float(np.sqrt(np.mean(start_delta**2))),
                restart_jump_rad_s=float(np.sqrt(np.mean(boundary**2))),
                restart_min_pelvis_m=float(x[last:,2].min()) if len(x)>last else None)


def static(old,out):
    rest=reserve_stance()
    if rest.shape!=(64,) or not np.array_equal(grid(rest),rest):
        raise ValueError("The stationary SONIC reference is not native FSQ")
    init(old,rest)
    model,decoder,_,listening,*_=HOSTS
    motions={}
    for variant in ("old_listening","old_decoder","native_hold"):
        sim=G1Simulation(model,decoder)
        history=[]
        trace=[]
        for i in range(100):
            frames,_=packet(variant,measured(sim),history,i*BLOCK_SECONDS,listening)
            advance(sim,frames,trace)
            history=frames[-2:]
        motions[variant]=scores(trace,len(trace))
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/"listening-rest.npy",rest)
    summary=dict(old_listening_mean_native_distance=float(np.abs(listening-rest).mean()),
                 samples=400,comparison=motions)
    (out/"standing.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)



def load_source(row):
    with np.load(row["path"],allow_pickle=False) as data:
        frames=data["fsq"].astype("f4")/16
        features=data["features"] if "features" in data else None
    voiced=None if features is None else (features[:,392]>=.5)|(features[:,384]>=.02)
    return frames,voiced


def make_protocol(source,out):
    def key(text):
        return hashlib.sha256(("listening-stop-v1/"+text).encode()).hexdigest()
    groups={}
    for f in sorted((source/"beat50").glob("*.npz")):
        with np.load(f,allow_pickle=False) as data:
            groups[str(f)]=(str(data["split"])!="train",str(data["speaker"]))
    people={person for held,person in groups.values() if not held}
    dev_people=set(sorted(people,key=key)[:max(3,round(len(people)*.2))])
    tests={p for held,p in groups.values() if held}
    if tests&(people|dev_people):
        raise ValueError("BEAT2 speaker split overlaps")
    rows=[]
    for path,(held,person) in groups.items():
        split="test" if held else "development" if person in dev_people else "train"
        rows.append(dict(path=path,split=split,group=person,domain="BEAT2"))
    held_kimodo={"lean","trace","handshake","high_five","bow"}
    dev_kimodo={"wave","count","shrug"}
    for f in sorted((source/"kimodo-validated").glob("*.npz")):
        with np.load(f,allow_pickle=False) as data:
            families=set(json.loads(str(data["meta"]))["families"])
        split="test" if families&held_kimodo else "development" if families&dev_kimodo else "train"
        rows.append(dict(path=str(f),split=split,group="+".join(sorted(families)),domain="Kimodo"))
    # Draw fixed source subsets per domain before sampling any temporal windows.
    selected=[]
    for domain,split in ((d,s) for d in ("BEAT2","Kimodo") for s in ("train","development","test")):
        group=[r for r in rows if (r["domain"],r["split"])==(domain,split)]
        cap={"train":144,"development":48,"test":64}[split]
        group=sorted(group,key=lambda r:key(Path(r["path"]).name))[:cap]
        for r in group:
            f=Path(r["path"])
            rng=np.random.default_rng(int(key(f.name)[:12],16))
            frames,voiced=load_source(r)
            if domain=="BEAT2":
                boundaries=np.flatnonzero(np.diff(np.r_[False,~voiced,False].astype(int)))
                acceptable=[(int(a),int(b)) for a,b in boundaries.reshape(-1,2)
                            if a>=10 and b-a>=2 and sum(voiced[max(0,a-6):a])>=2]
                chosen=[]
                for subset in [[(a,b) for a,b in acceptable if b<len(frames) and b-a<=7],
                               [(a,b) for a,b in acceptable if b==len(frames) or b-a>7]]:
                    if subset:
                        chosen.append(subset[rng.integers(len(subset))])
                for a,b in chosen:
                    end=min(b,a+35)
                    # Keep genuine captured quiet flags and only replay an immediately audible restart.
                    stop=min(len(frames),end+8) if end==b else end
                    selected.append(dict(**r,case=f.stem+f":{a}",pre=max(0,a-20),start=a,
                                         end=end,suffix=stop,synthetic=False))
            else:
                if len(frames)<20:
                    continue
                # Natural source movement prefix and suffix, with an imposed conversational pause.
                a=int(rng.integers(11,len(frames)-7))
                quiet=int(rng.integers(3,13))
                selected.append(dict(**r,case=f.stem+":restart",pre=max(0,a-20),start=a,
                                     end=a+quiet,suffix=min(len(frames),a+7),synthetic=True))
                if (int(key(f.name)[:8],16)%3)==0:
                    a=len(frames)
                    selected.append(dict(**r,case=f.stem+":ending",pre=max(0,a-20),start=a,
                                         end=a+24,suffix=a,synthetic=True))
    frozen=dict(beat_test_speakers=sorted(tests),beat_development_speakers=sorted(dev_people),
                kimodo_test_families=sorted(held_kimodo),kimodo_development_families=sorted(dev_kimodo),
                versions="SHA256 per-source deterministic selection; genuine BEAT2 flags, inserted Kimodo silence",
                cases=selected)
    (out/"transition-protocol.json").write_text(json.dumps(frozen,indent=2))
    print("Frozen windows",dict(Counter(r["split"]+"/"+r["domain"] for r in selected)),flush=True)
    return selected


def by_branch(case,model=None,collect=False):
    source,voiced=load_source(case)
    pre,start,end=map(case.__getitem__,("pre","start","end"))
    previous=source[pre:start].reshape(-1,64)
    robot,sonic,_,_,rest,_=HOSTS
    sim=G1Simulation(robot,sonic)
    advance(sim,np.tile(rest,(14,1)))
    advance(sim,previous)
    # Eligibility depends only on the unmodified physical prefix.
    if sim.data.qpos[2]<.52 or np.linalg.norm(measured(sim)[58:60])>.82:
        return dict(case=case["case"],skip="failed shared physical prefix",domain=case["domain"],split=case["split"])
    start_velocity=sim.data.qvel[6:].copy()
    saved=snapshot(sim)
    if case["synthetic"]:
        quiet=np.repeat(rest[None],end-start,axis=0)
        suffix=source[start:case["suffix"]]
    else:
        quiet=source[start:end]
        suffix=source[end:case["suffix"]]
        if len(suffix):
            next_quiet=np.flatnonzero(~voiced[end:case["suffix"]])
            if len(next_quiet):
                suffix=suffix[:next_quiet[0]]
    tested=TEACHERS if collect else METHODS+("candidate",)
    by_method={}
    for method in tested:
        sim=resume(saved)
        history=previous[-2:]
        trace,rows=[],[]
        for i,raw in enumerate(quiet):
            frames,features=packet(method,measured(sim),history,i*BLOCK_SECONDS,raw)
            advance(sim,frames,trace)
            history=frames[-2:]
            if collect:
                rows.append((features,frames))
        # The first actual voiced packet passes through without interpolation or detour.
        voiced_pass=np.ascontiguousarray(suffix.reshape(-1,64))
        advance(sim,voiced_pass,trace)
        score=scores(trace,len(quiet)*4,start_velocity)
        score["suffix_fall"]=bool(score["restart_min_pelvis_m"] is not None and score["restart_min_pelvis_m"]<.48)
        score["suffix_tokens"]=len(voiced_pass)
        score["suffix_sha256"]=hashlib.sha256(voiced_pass.tobytes()).hexdigest()
        by_method[method]=(score,rows)
    report=dict(case=case["case"],name=Path(case["path"]).stem,domain=case["domain"],group=case["group"],
                split=case["split"],synthetic=case["synthetic"],quiet_blocks=len(quiet),
                restart=bool(len(suffix)),prefix_sha256=hashlib.sha256(previous.tobytes()).hexdigest())
    if collect:
        decision=lambda item: (4*item["fall"]+2*item["suffix_fall"]+
                                .12*item["mean_speed_rad_s"]+.18*item["final_speed_rad_s"]+
                                .45*item["planar_drift_m"]+.10*item["max_tilt_sine"]+
                                .035*item["stop_jump_rad_s"]+.04*item["restart_jump_rad_s"]+
                                .008*item["quiet_accel_rms_rad_s2"])
        winner=min(by_method,key=lambda m:decision(by_method[m][0]))
        report["teacher"]=winner
        report["scores"]={m:item[0] for m,item in by_method.items()}
        # Always retain an admissible target. Discard groups whose entire rollouts fell.
        report["samples"]=[] if by_method[winner][0]["fall"] or by_method[winner][0]["suffix_fall"] else by_method[winner][1]
    else:
        report["scores"]={m:item[0] for m,item in by_method.items()}
        if len({items[0]["suffix_sha256"] for items in by_method.values()})!=1:
            raise ValueError("A method modified its voiced continuation")
    return report


def pool(case_list,old,rest,workers,collect,candidate=None,candidate_path=None):
    direction=candidate_path if candidate is None else candidate
    with ProcessPoolExecutor(workers,initializer=init,initargs=(old,rest,direction)) as executor:
        yield from executor.map(_extract if collect else by_branch,case_list,chunksize=2)


def _extract(case):
    return by_branch(case,collect=True)


def collect_data(old,source,out,workers):
    rest=np.load(out/"listening-rest.npy",allow_pickle=False)
    all_cases=make_protocol(source,out)
    eligible=[row for row in all_cases if row["split"]!="test"]
    rows={"train":[],"development":[]}
    summaries=[]
    for index,result in enumerate(pool(eligible,old,rest,workers,True),1):
        rows[result["split"]].extend(result.pop("samples",[]))
        summaries.append(result)
        if index%50==0:
            print("Physical teacher transitions",index,len(eligible),flush=True)
    for split,examples in rows.items():
        if len(examples)<50:
            raise ValueError("Not enough non-falling physical training samples: "+split)
        fields=examples[0][0]
        arrays={k:np.concatenate([f[k] for f,_ in examples]) for k in fields}
        arrays["target"]=np.stack([y for _,y in examples])
        np.savez_compressed(out/("transitions-"+split+".npz"),**arrays)
    (out/"teacher-physics.json").write_text(json.dumps(summaries,indent=2))
    print("Selected teacher counts",dict(Counter(r.get("teacher","prefix failed") for r in summaries)),
          "blocks",{k:len(v) for k,v in rows.items()},flush=True)


def evaluate_data(old,out,workers):
    rest=np.load(out/"listening-rest.npy",allow_pickle=False)
    cases=json.loads((out/"transition-protocol.json").read_text())["cases"]
    cases=[row for row in cases if row["split"]=="test"]
    model=out/"listening-stop.onnx"
    results=list(pool(cases,old,rest,workers,False,candidate_path=model))
    accepted=[row for row in results if "scores" in row]
    by_group={}
    for group in ("all","BEAT2","Kimodo","restart","ending"):
        rows=[r for r in accepted if group in ("all",r["domain"],"restart" if r["restart"] else "ending")]
        if not rows:
            continue
        group_report={}
        for method in METHODS+("candidate",):
            values=[row["scores"][method] for row in rows]
            averages={key:float(np.mean([row[key] for row in values]))
                      for key in ("planar_drift_m","final_speed_rad_s","mean_speed_rad_s",
                                  "quiet_accel_rms_rad_s2","stop_jump_rad_s","restart_jump_rad_s")}
            group_report[method]=dict(n=len(rows),fall=sum(v["fall"] for v in values),
                                      suffix_fall=sum(v["suffix_fall"] for v in values),**averages)
        by_group[group]=group_report
    result=dict(heldout_total=len(cases),prefix_failures=len(cases)-len(accepted),
                corpus=by_group,per_case=results,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    (out/"heldout-physics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="per_case"},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--stage",choices=("static","collect","evaluate"),default="static")
    ap.add_argument("--source",type=Path)
    ap.add_argument("--workers",type=int,default=5)
    args=ap.parse_args()
    if args.stage=="static":
        static(args.old,args.out)
    elif args.stage=="collect":
        collect_data(args.old,args.source,args.out,args.workers)
    else:
        evaluate_data(args.old,args.out,args.workers)


if __name__=="__main__":
    main()

