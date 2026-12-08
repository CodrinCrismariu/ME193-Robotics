"""Run the frozen silence stress test with archived voiced proposals and live G1 feedback."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import onnxruntime as ort
import soundfile as sf

from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from head_display.speech_activity import samples_mask
from professor_action.silence_audit import DECAY_S, audio_clock, audit, digest, kinematics, read, spans
from sonic import ASSETS, G1Simulation, session

HZ = 50
Q = 1/HZ


def archived_inputs(root, protocol):
    for key,name in (("question","microphone.wav"),("professor_reply","voice.wav")):
        spec=protocol["sources"][key]
        file=root/name
        info=sf.info(file)
        if info.frames!=spec["samples"] or info.samplerate!=spec["sample_rate_hz"] or digest(file)!=spec["sha256"]:
            raise ValueError(f"Retained PCM changed: {file}")
    wav,rate=sf.read(root/"voice.wav",dtype="int16")
    cuts=read(root/"face.json")["phrase_cuts"]
    expected=np.load(root/"sonic-tokens.npy",allow_pickle=False)
    actual=[np.load(root/str(i)/"sonic-tokens.npy",allow_pickle=False) for i in range(len(cuts))]
    if wav.ndim!=1 or expected.shape[1]!=64 or not np.array_equal(np.concatenate(actual),expected):
        raise ValueError("Archived phrase proposals do not reproduce the continuous SONIC stream")
    return wav,rate,cuts,actual,expected


def earlier_policy(source, nominal, frames):
    spec=importlib.util.spec_from_file_location("silence_frozen_earlier_token_policy",source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy=module.TokenPolicy(nominal)
    state=policy.start(np.random.default_rng(193))
    return state.predict(np.zeros(((frames+3)//4,394),"f4"),quiet_reference=True)


def prepare(name, case, protocol, root, scratch, source, seed_quiet, switch=None):
    wav,rate,cuts,parts,_=source
    start=protocol["cases"][0]["response_start_s"] if switch is not None else case["response_start_s"]
    start_tick=round(start*HZ)
    insertion=case.get("insertions",[])
    chunks=[]; cursor=0
    for pause in insertion:
        at=pause["before_original_sample"]
        chunks.extend((wav[cursor:at],np.zeros(pause["zero_samples"],np.int16)))
        cursor=at
    chunks.append(wav[cursor:])
    combined=np.concatenate(chunks)
    if switch is not None:
        combined=combined[:round((switch-start_tick)*rate/HZ)]
    reply_s=len(combined)/rate
    turns_pv=case.get("minimum_post_reply_listening_s",case.get("listening_after_switch_s",6.))
    duration=int(np.ceil((start+reply_s+turns_pv)*HZ-1.e-8))
    spoken=np.zeros(duration,bool)
    listening=seed_quiet[:duration].copy()
    prior=seed_quiet[:duration].copy()
    activity=samples_mask(combined,rate)
    spoken[start_tick:start_tick+len(activity)]=activity
    response=np.arange(start_tick,min(duration,start_tick+len(activity)))
    sample=(response-start_tick+.5)*rate/HZ
    original=sample.copy(); in_gap=np.zeros(len(sample),bool); restart=[]; added=0
    for pause in insertion:
        left=pause["before_original_sample"]+added
        right=left+pause["zero_samples"]
        in_gap|=(sample>=left)&(sample<right)
        original[sample>=right]-=pause["zero_samples"]
        restart.append(dict(gap_start_s=start+left/rate,gap_end_s=start+right/rate))
        added+=pause["zero_samples"]
    cut_frames=[round(b*rate) for _,_,b in cuts]
    cut_indices=np.clip(np.searchsorted(cut_frames,original,side="right"),0,len(cuts)-1)
    for i,(_,a,b) in enumerate(cuts):
        use=(cut_indices==i)&~in_gap
        if not use.any():
            continue
        base=round(a*rate)
        # The last archived part appends learned settling tokens after its voice.
        # The named response uses only its PCM-duration portion.
        cap=min(len(parts[i]),round((b-a)*HZ))
        frame=np.clip(np.floor((original[use]-base)*HZ/rate).astype(int),0,cap-1)
        prior[response[use]]=parts[i][frame]
    folder=scratch/name
    folder.mkdir()
    voice=folder/"voice.wav"
    sf.write(voice,combined,rate,subtype="PCM_16")
    question=root/"microphone.wav"
    if not insertion and switch is None and not np.array_equal(sf.read(voice,dtype="int16")[0],wav):
        raise ValueError("Unchanged PCM test changed audio samples")
    def shifted(boundary, before=False):
        original=round(boundary*rate)
        delay=sum(p["zero_samples"] for p in insertion if p["before_original_sample"]<original
                  or (not before and p["before_original_sample"]==original))
        return (original+delay)/rate
    intervals=[[shifted(a),min(reply_s,shifted(b,before=True))] for _,a,b in cuts if shifted(a)<reply_s]
    note=dict(case=name,folder="",question_start_s=0.,question_duration_s=sf.info(question).duration,
              response_start_s=start,response_duration_s=reply_s,phrase_spans_s=intervals,
              question_path=str(question.resolve()),voice_path=str(voice.resolve()),question_sha256=digest(question),voice_sha256=digest(voice))
    timeline=dict(turns=[note],duration_s=duration/HZ,physics_ticks=duration,physics_hz=HZ)
    (folder/"timeline.json").write_text(json.dumps(timeline),encoding="utf8")
    return dict(prior=prior,quiet=listening,spoken=spoken,question_ticks=start_tick,reply_finish_s=start+reply_s,
                timeline=timeline,folder=folder,restart=restart)


def state_hash(sim, previous, velocity):
    doubles=np.concatenate((sim.data.qpos,sim.data.qvel,sim.data.act,sim.data.qacc_warmstart,sim.last,
                            *[window.ravel() for window in sim.history],previous,velocity))
    return hashlib.sha256(doubles.tobytes()).hexdigest()


def integrate(plan, variant, runtime, old_prefix=None, switch=None):
    mj,sonic_decoder,state_decoder,model_path,native_path=runtime
    sim=G1Simulation(mj,sonic_decoder)
    controller=None if variant=="earlier" else ListeningControl(model_path if variant=="learned" else native_path)
    previous=np.zeros(64,"f4"); velocity=np.zeros_like(previous)
    refs=[]; poses=[sim.data.qpos.copy()]; speeds=[sim.data.qvel.copy()]
    cache_start=0; stop_hash=None
    for i,proposed in enumerate(plan["prior"]):
        time=i/HZ
        measured=body_state(sim.data.qpos[7:],sim.data.qvel[6:],sim.data.qpos[3:7],sim.data.qvel[3:6])
        audible=plan["spoken"][i]
        if switch is not None and i==switch:
            stop_hash=state_hash(sim,previous,velocity)
            if controller:
                controller.previous=previous.copy();controller.velocity=velocity.copy();controller.available=True
        if old_prefix is not None and (i<switch or (variant=="earlier" and i<4*((switch+3)//4))):
            ref=old_prefix["references"][i]
        elif variant=="earlier" or audible:
            if variant=="earlier":
                refresh=i%4==0
            else:
                refresh=i==0 or not plan["spoken"][i-1] or i-cache_start>=4
            if refresh:
                block=plan["prior"][i:i+4]
                block=np.pad(block,((0,4-len(block)),(0,0)),mode="edge")
                quiet=variant=="earlier" and (i<plan["question_ticks"] or time>=plan["reply_finish_s"])
                feed=dict(body=measured[None],previous=previous[None],velocity=velocity[None],proposal=block[None],
                          quiet=np.array([[quiet]],"f4"),available=np.array([[i>0]],"f4"))
                decoded=state_decoder.run(["frames"],feed)[0][0]
                frames=(np.clip(np.rint(decoded*16),-16,15)/16).astype("f4")
                cache_start=i
            ref=frames[i-cache_start]
            if controller:
                ref=controller.apply(ref,True,measured)
        else:
            ref=controller.apply(controller.rest,False,measured)
        sim.step(ref)
        velocity=ref-previous;previous=ref.copy()
        poses.append(sim.data.qpos.copy());speeds.append(sim.data.qvel.copy());refs.append(ref.copy())
    return dict(poses=np.asarray(poses),qvel=np.asarray(speeds),references=np.asarray(refs),stop_state_sha256=stop_hash)


def motion(run):
    points,*_=kinematics(run["poses"])
    velocities={key:np.linalg.norm(np.diff(points[key],axis=0),axis=2)*HZ for key in ("wrist_world","palm_surface_torso")}
    return velocities


def switch_tick(plan,result,case):
    wave=motion(result)["wrist_world"]
    t=np.arange(len(wave))/HZ
    phases,*_=audio_clock(plan["timeline"],t+Q/2,Q,Path("."))
    audible=phases=="audible_speech"
    lo,hi=(plan["question_ticks"]+round(s*HZ) for s in case["switch_selection_response_relative_s"])
    steps=round(case["selection_window_s"]*HZ)
    for index in range(lo,hi+1):
        recent=wave[index-steps:index]
        if audible[index] and recent.mean(axis=0).max()>=case["minimum_prior_world_wrist_mean_m_s"]:
            return index,float(recent.mean(axis=0).max())
    raise ValueError("Earlier-policy rollout has no eligible moving switch in the frozen interval")


def collect(plan, run, variant, switch=None):
    path=plan["folder"]/f"{variant}.npz"
    frames=len(run["references"])
    begin=0 if switch is None else switch
    timing=np.arange(begin,frames)/HZ
    timeline=plan["folder"]/"timeline.json"
    if switch is not None:
        # The identical prefix establishes the fork state and cannot be
        # changed by the listener under evaluation. Score its eight seconds only.
        timeline=plan["folder"]/"timeline-post-switch.json"
        timeline.write_text(json.dumps(dict(turns=[],duration_s=len(timing)/HZ)),encoding="utf8")
    np.savez_compressed(path,poses=run["poses"][begin:].astype("f4"),references=run["references"][begin:],
                        time=timing.astype("f4"),fps=HZ)
    scored=audit(timeline,path,Path("."))
    velocities=motion(run)["palm_surface_torso"].max(axis=1)
    joint=np.rad2deg(np.abs(np.diff(run["poses"][:,7:],axis=0))).max(axis=1)
    restarts=[]
    for gap in plan["restart"]:
        words=[row for row in scored["intervals"] if row["kind"]=="audible_speech" and row["start_s"]>=gap["gap_end_s"]-.021]
        if not words:
            raise ValueError("Inserted gap has no audible restart")
        a=round(words[0]["start_s"]*HZ)
        lo=round(gap["gap_start_s"]*HZ)
        restarts.append(dict(**gap,first_audible_s=a/HZ,first_second_mean_palm_surface_torso_m_s=float(velocities[a:a+HZ].mean()),
                             quiet_boundary_joint_step_deg=float(joint[lo:lo+24].max()),restart_joint_step_deg=float(joint[a:a+24].max())))
    phase,*_=audio_clock(read(timeline),timing+Q/2,Q,Path("."))
    immediate=[]
    for a,b in spans(phase!="audible_speech"):
        recent=joint[begin+a:begin+min(b,a+round(DECAY_S*HZ))]
        rel=a+int(np.argmax(recent))
        immediate.append(dict(silence_start_s=float(timing[a]),peak_s=float(timing[rel]),kind=str(phase[rel]),max_joint_step_deg=float(recent.max())))
    largest=sorted(immediate,key=lambda row:row["max_joint_step_deg"],reverse=True)[:5]
    path.unlink()
    return dict(audit=scored,restarts=restarts,largest_immediate_silence_steps=largest,stop_state_sha256=run["stop_state_sha256"])


def decision(protocol, baseline, trial):
    limits=protocol["promotion"]
    thresholds=limits["settled"]
    keys={"wrist_world":"world_wrist_p95_m_s_max","wrist_torso":"torso_relative_wrist_p95_m_s_max",
          "palm_surface_world":"world_palm_surface_p95_m_s_max","palm_surface_torso":"torso_relative_palm_surface_p95_m_s_max",
          "feet_world":"world_foot_p95_m_s_max","world_palm_surface_half_second_displacement_m":"world_palm_surface_half_second_displacement_max_m",
          "torso_angular_p95_deg_s":"torso_angular_p95_deg_s_max"}
    misses=[]; compared=0
    def check(name,actual,bound,direction):
        bad=actual>bound if direction=="max" else actual<bound
        if bad:
            misses.append(dict(metric=name,actual=float(actual),limit=float(bound),direction=direction))
    ar=trial["audit"]; old=baseline["audit"]
    for index,(actual,ref) in enumerate(zip(ar["intervals"],old["intervals"],strict=True)):
        if actual["settled_s"]<thresholds["apply_per_interval_with_minimum_settled_s"]:
            continue
        compared+=1
        label=f"{actual['kind']} @{actual['start_s']:.2f}"
        metrics=actual["settled_metrics"]
        for name,bound in keys.items():
            check(label+" "+name,metrics[name],thresholds[bound],"max")
        speed=ref["settled_metrics"]["palm_surface_world"]
        if speed>thresholds["apply_reduction_if_baseline_world_palm_surface_p95_above_m_s"]:
            check(label+" minimum reduction",metrics["palm_surface_world"],speed*(1.-thresholds["minimum_world_palm_surface_p95_reduction_fraction"]),"max")
    stability=ar["aggregates"]["full_trace"]["stability"]
    braking=ar["aggregates"]["immediate_nonspeech"]["stability"]
    check("pelvis min height",stability["min_pelvis_m"],limits["stability"]["minimum_pelvis_height_m"],"min")
    check("torso max tilt",stability["max_torso_tilt_deg"],limits["stability"]["maximum_torso_tilt_deg"],"max")
    check("full trace no-foot-contact",stability["max_no_foot_contact_s"],limits["stability"]["max_no_foot_contact_s"],"max")
    check("immediate nonspeech joint step",braking["max_joint_step_deg"],limits["immediate"]["maximum_joint_step_deg"],"max")
    check("immediate nonspeech no-foot-contact",braking["max_no_foot_contact_s"],limits["immediate"]["max_no_foot_contact_s"],"max")
    expression=ar["aggregates"]["ordinary_audible_speech"]
    for phrase in limits["expression"]["metrics"] if expression else ():
        geom,metric=phrase.split()
        actual=ar["aggregates"]["ordinary_audible_speech"]["motion"][geom][metric]
        ref=old["aggregates"]["ordinary_audible_speech"]["motion"][geom][metric]
        check(phrase+" preservation",actual,ref*limits["expression"]["preserve_min_fraction"],"min")
    for new,replay in zip(trial["restarts"],baseline["restarts"],strict=True):
        check(f"expression after restart at {new['first_audible_s']}",new["first_second_mean_palm_surface_torso_m_s"],
              replay["first_second_mean_palm_surface_torso_m_s"]*.60,"min")
    return dict(passes=(not misses and compared>0),settled_intervals_checked=compared,failed=misses)


def main(args):
    protocol=read(args.protocol)
    listener_source=Path(__file__).resolve().parents[1]/"head_display/listening_control.py"
    runtime_hashes={name:digest(args.learned/name) for name in ("listening-stop.onnx","listening-anchor.onnx","listening-handoff.onnx","listening-rest.npy","listening-transition.json") if (args.learned/name).is_file()}
    runtime_hashes["listening_control.py"]=digest(listener_source)
    source=archived_inputs(args.source,protocol)
    quiet=earlier_policy(args.earlier,args.nominal,3200)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    body=ort.InferenceSession(str(args.nominal/"state-decoder.onnx"),opts,providers=["CPUExecutionProvider"])
    if not (args.learned/"listening-stop.onnx").is_file():
        raise ValueError("Learned listener checkpoint missing")
    runtime=(mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml")),session("model_decoder"),body,args.learned,args.nominal)
    cases={row["case"]:row for row in protocol["cases"]}
    records={}; fixed_source=None; reference=None; switch=None; switch_proof=None
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="listening-stress-",dir=args.out.parent) as path:
        path=Path(path)
        for case,row in cases.items():
            stop=case=="listen_from_moving"
            if stop:
                switch,previous_speed=switch_tick(fixed_source,reference,row)
            plan=prepare(case,row,protocol,args.source,path,source,quiet,switch if stop else None)
            metrics={}
            for method in ("earlier","fixed_native","learned"):
                trial=integrate(plan,method,runtime,old_prefix=reference if stop else None,switch=switch if stop else None)
                if stop:
                    for prop,n in (("poses",switch+1),("qvel",switch+1),("references",switch)):
                        if not np.array_equal(trial[prop][:n],reference[prop][:n]):
                            raise ValueError(f"Moving switch {prop} differs from fixed prefix")
                if case=="long_natural" and method=="earlier":
                    fixed_source,reference=plan,trial
                metrics[method]=collect(plan,trial,method,switch if stop else None)
            if stop:
                proofs={m:r["stop_state_sha256"] for m,r in metrics.items()}
                if len(set(proofs.values()))!=1:
                    raise ValueError("Controller or simulator state at the listening switch changed")
                switch_proof=dict(tick=switch,session_s=switch/HZ,preceding_mean_wrist_speed_m_s=previous_speed,
                                  shared_state_sha256=next(iter(proofs.values())),shared_prefix_poses_qvel_references_verified=True,
                                  promotion_scored_post_switch_only=True)
            for method,receipt in metrics.items():
                receipt["promotion"]=decision(protocol,metrics["earlier"],receipt)
            # Retain only the diagnostics needed to reproduce the decision without keeping trajectories.
            records[case]={method:dict(promotion=v["promotion"],restarts=v["restarts"],largest_immediate_silence_steps=v["largest_immediate_silence_steps"],
                                       settled=v["audit"]["aggregates"]["settled_nonspeech"],
                                       expression=v["audit"]["aggregates"]["ordinary_audible_speech"],
                                       immediate_nonspeech=v["audit"]["aggregates"]["immediate_nonspeech"]["stability"],
                                       support=v["audit"]["aggregates"]["full_trace"]["stability"],
                                       quiet_intervals=[u for u in v["audit"]["intervals"] if 'settled_metrics' in u])
                           for method,v in metrics.items()}
            print(case,[(name,v["promotion"]["passes"],len(v["promotion"]["failed"])) for name,v in metrics.items()],flush=True)
    report=dict(protocol_sha256=digest(args.protocol),archived_proposals_sha256=digest(args.source/"sonic-tokens.npy"),
                earlier_token_source_sha256=digest(args.earlier), learned_listener_sha256=digest(args.learned/"listening-stop.onnx"),
                runtime_sha256=runtime_hashes,
                earlier_comparator="Frozen earlier TokenPolicy silent proposals with deterministic seed 193, historical whole-response state-decoder gating, and mapped archived voiced proposals. Post-reply quiet tape is synthesized from the old policy, not an exact recovery of hidden board token history.",
                matched_voiced_input="Identical retained original phrase tokens, mapped by exact original PCM sample positions; native and learned variants reuse the same speech_activity and ListeningControl runtime.",
                stop_from_moving=switch_proof,cases=records)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","source","earlier","nominal","learned","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
