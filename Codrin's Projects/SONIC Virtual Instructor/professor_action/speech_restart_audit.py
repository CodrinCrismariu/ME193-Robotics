"""Locate G1 motion spikes relative to the verified professor PCM clock."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from head_display.speech_activity import wav_mask
from professor_action.silence_audit import TURN_ROOT, audio_clock, kinematics, read, source_file, spans
from sonic import ASSETS, G1Simulation, session


def speech_clock(timeline, time, root):
    speaking = np.zeros(len(time), bool)
    reply = np.zeros(len(time), bool)
    for turn in timeline["turns"]:
        wav = source_file(root / turn["folder"], turn, "voice")
        tick = round(turn["response_start_s"] * 50)
        if abs(time[tick] - turn["response_start_s"]) > 1.e-5:
            raise ValueError("Professor clip clock is not aligned to a reference tick")
        mask = wav_mask(wav)
        speaking[tick:tick + len(mask)] = mask
        reply[tick:tick + len(mask)] = True
    return speaking, reply


def phase_masks(speaking, reply, radius=8):
    elapsed = np.full(len(speaking), "", dtype="U25")
    elapsed[~speaking & reply] = "pause"
    elapsed[~speaking & ~reply] = "listening_or_tail"
    elapsed[speaking] = "active_speech"
    intervals = list(spans(speaking))
    for (a, b), (next_onset, _) in zip(intervals, intervals[1:]+[(len(speaking),0)]):
        elapsed[a:min(a+radius,b)] = "voiced_onset"
        elapsed[b:min(b+radius,next_onset)] = "voiced_offset"
    return elapsed


def measure(poses, time, ordinary, labels, joints, expected_speaking):
    positions, *_ = kinematics(poses)
    values = dict(
        joint_step_deg=np.rad2deg(np.abs(np.diff(poses[:,7:], axis=0))),
        palm_surface_world_m_s=np.linalg.norm(np.diff(positions["palm_surface_world"],axis=0),axis=2)*50,
        palm_surface_torso_m_s=np.linalg.norm(np.diff(positions["palm_surface_torso"],axis=0),axis=2)*50,
    )
    edges = np.r_[0,np.flatnonzero(np.diff(expected_speaking))+1]
    phases = {}
    for label, mask in [("all",np.ones(len(time),bool)),("ordinary_audible",ordinary),
                        *((label,labels==label) for label in np.unique(labels))]:
        summary = {}
        for measure, value in values.items():
            v = value.max(axis=1)
            if not mask.any():
                continue
            peak = np.flatnonzero(mask)[np.argmax(v[mask])]
            edge = edges[np.searchsorted(edges,peak,side="right")-1]
            summary[measure] = dict(p95=round(float(np.quantile(v[mask],.95)),4),
                                    peak=round(float(v[peak]),4),at_s=round(float(time[peak]),2),
                                    phase=str(labels[peak]),control_speaking=bool(expected_speaking[peak]),
                                    seconds_since_pcm_gate_edge=round(float(time[peak]-time[edge]),2))
            if measure == "joint_step_deg":
                summary[measure]["joint"] = joints[np.argmax(value[peak])]
        phases[label] = dict(ticks=int(mask.sum()),motion=summary)
    return phases


def audit(baseline, native, root):
    model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    docs = [read(folder/"timeline.json") for folder in (baseline,native)]
    baseline_turns, native_turns = [doc["turns"] for doc in docs]
    fields = ("voice_sha256","response_start_s","response_duration_s","question_start_s","question_sha256")
    for a,b in zip(baseline_turns,native_turns,strict=True):
        if any(a[k]!=b[k] for k in fields):
            raise ValueError("Trace inputs or PCM clocks differ")
    with np.load(baseline/"trace.npz",allow_pickle=False) as a, np.load(native/"trace.npz",allow_pickle=False) as b:
        if not np.array_equal(a["time"],b["time"]) or int(a["fps"])!=50 or int(b["fps"])!=50:
            raise ValueError("Paired references need the same 50 Hz clock")
        time = np.arange(len(a["time"]))/50
        speaking, reply = speech_clock(docs[1],time,root)
        if "speaking" in b.files and not np.array_equal(b["speaking"],speaking):
            raise ValueError("Audited PCM mask disagrees with the native reference clock")
        labels = phase_masks(speaking,reply)
        phase,_,ordinary,_ = audio_clock(docs[0],time+.01,.02,root)
        ordinary = ordinary & (phase=="audible_speech")
        return dict(clock_hz=50,transition_window_s=.16,
                    ordinary_audible_definition="Original waveform-centered motion audit, shared mask across both traces.",
                    control_activity_ticks=int(speaking.sum()),
                    baseline=measure(a["poses"],time,ordinary,labels,joints,speaking),
                    native=measure(b["poses"],time,ordinary,labels,joints,speaking))


def input_archive(board, labels, scored, turns_root, output):
    data = {}
    for label in labels:
        folder = board/label
        clips = read(folder/"presentation.json")["browser"]
        first = clips[0]["start"]
        ticks = 50 + int(np.ceil((clips[-1]["start"]-first+clips[-1]["seconds"]+2.)*50))
        references = np.zeros((ticks,64),"f4")
        speaking, reply = np.zeros(ticks,bool), np.zeros(ticks,bool)
        for item in clips:
            part = folder/str(item["part"])
            offset = 50 + round((item["start"]-first)*50)
            mask = wav_mask(part/"voice.wav")
            ref = np.load(part/"sonic-tokens.npy", allow_pickle=False)
            n = len(mask)
            if len(ref)<n:
                if n-len(ref)>1:
                    raise ValueError(f"Unexpected reference duration for {label}/{item['part']}")
                ref = np.pad(ref,((0,n-len(ref)),(0,0)),mode="edge")
            references[offset:offset+n] = ref[:n]
            speaking[offset:offset+n] = mask
            reply[offset:offset+n] = True
        data[f"{label}:references"] = references
        data[f"{label}:speaking"] = speaking
        data[f"{label}:reply"] = reply
    doc = read(scored/"timeline.json")
    with np.load(scored/"trace.npz",allow_pickle=False) as trace:
        time = np.arange(len(trace["time"]))/50
        data["scored:speaking"], data["scored:reply"] = speech_clock(doc,time,turns_root)
        phase,_,ordinary,_ = audio_clock(doc,time+.01,.02,turns_root)
        data["scored:ordinary"] = ordinary & (phase=="audible_speech")
        data["scored:references"] = trace["references"]
        data["scored:poses"] = trace["poses"]
    data["labels"] = np.asarray(labels)
    np.savez_compressed(output,**data)


def native_tokens(values):
    return (np.clip(np.rint(np.asarray(values)*16),-16,15)/16).astype("f4")


def blend(anchor, target, step, ticks):
    u = min(1.,step/ticks)
    return native_tokens(anchor+(target-anchor)*(u*u*(3-2*u)))


def simulate(inputs, speaking, model, robot, feedback, bundle, release, onset, state_aware,
             quiet_confirm=0, fade=False):
    simulation = G1Simulation(model,robot)
    control = ListeningControl(bundle)
    previous = control.rest.copy()
    velocity = np.zeros(64,"f4")
    anchor = previous.copy()
    initiated = 0
    prior = False
    frames = None
    poses = [simulation.data.qpos.copy()]
    for i,(candidate,active) in enumerate(zip(inputs,speaking,strict=True)):
        if bool(active) != prior:
            anchor, initiated, frames = previous.copy(), i, None
        k = i-initiated
        if active:
            if state_aware and k<onset:
                if frames is None or k%4==0:
                    d = simulation.data
                    body = body_state(d.qpos[7:],d.qvel[6:],d.qpos[3:7],d.qvel[3:6])
                    block = inputs[i:i+4]
                    block = np.pad(block,((0,4-len(block)),(0,0)),mode="edge")
                    frames = feedback.run(["frames"],dict(body=body[None],previous=previous[None],
                        velocity=velocity[None],proposal=block[None],quiet=np.zeros((1,1),"f4"),
                        available=np.array([[i>0]],"f4")))[0][0]
                residual = native_tokens(frames[k%4]) - candidate
                weight = 1-(k+1)/onset if fade else 1.
                candidate = native_tokens(candidate + weight*residual)
            if onset and k<onset:
                candidate = blend(anchor,candidate,k+1,onset)
            out = control.apply(candidate,True)
        elif release:
            out = blend(anchor,control.rest,max(0,k+1-quiet_confirm),release)
        else:
            out = control.apply(candidate,False)
        if release and not active:
            control.previous = out.copy()
            control.available = True
        velocity, previous = out-previous, out
        simulation.step(out)
        poses.append(simulation.data.qpos.copy())
        prior = bool(active)
    return np.asarray(poses)


def replay_metrics(poses, mask, labels, ordinary):
    pos, *_ = kinematics(poses)
    palm = np.linalg.norm(np.diff(pos["palm_surface_world"],axis=0),axis=2).max(axis=1)*50
    step = np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0))).max(axis=1)
    transition = (labels=="voiced_onset") | (labels=="voiced_offset")
    settled = np.zeros(len(mask),bool)
    for a,b in spans(~mask):
        settled[min(a+24,b):b] = True
    return dict(onset_max_deg=float(step[labels=="voiced_onset"].max()),
                offset_max_deg=float(step[labels=="voiced_offset"].max()),
                transition_p95_deg=float(np.quantile(step[transition],.95)),
                palm_activity_p95_m_s=float(np.quantile(palm[ordinary],.95)),
                settled_palm_p95_m_s=float(np.quantile(palm[settled],.95)),
                max_joint_step_deg=float(step.max()),min_pelvis_m=float(poses[:,2].min()))


def run_calibration(archive,bundle,out,debounce=False):
    variants = dict(historical_hard_gate=(0,0,False),release_only=(8,0,False),
                    short_onset=(8,4,False),equal_ramps=(8,8,False),longer_onset=(8,12,False),
                    longer_release=(12,8,False),state_aware_onset=(8,8,True))
    if debounce:
        variants = dict(historical_hard_gate=(0,0,False,0,False),
                        fade_160=(8,8,True,2,True),fade_240=(12,12,True,2,True),
                        plain_240=(12,12,False,2,False))
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    robot = session("model_decoder")
    options = ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    feedback = ort.InferenceSession(str(bundle/"state-decoder.onnx"),options,providers=["CPUExecutionProvider"])
    results = {}
    with np.load(archive,allow_pickle=False) as data:
        calibration_labels = data["labels"].tolist()
        for label in (*calibration_labels,"scored"):
            mask,reply,refs = (data[f"{label}:{name}"] for name in ("speaking","reply","references"))
            ordinary = data["scored:ordinary"] if label=="scored" else mask
            phases = phase_masks(mask,reply)
            rows = {}
            if label=="scored":
                # Freeze on the independent calibration rows before looking at the scored case.
                def score(name):
                    metrics = [results[k][name] for k in calibration_labels]
                    key = "max_joint_step_deg" if debounce else "transition_p95_deg"
                    return max(m[key] for m in metrics)
                eligible = [name for name in variants if name!="historical_hard_gate" and all(
                    results[k][name]["min_pelvis_m"] >= .50 for k in calibration_labels)]
                winner = min(eligible,key=score) if eligible else "historical_hard_gate"
                names = list(dict.fromkeys(("historical_hard_gate",winner)))
                rows["original_trace"] = replay_metrics(data["scored:poses"],mask,phases,ordinary)
            else:
                names = variants
            for name in names:
                poses = simulate(refs,mask,model,robot,feedback,bundle,*variants[name])
                rows[name] = {k:round(v,5) for k,v in replay_metrics(poses,mask,phases,ordinary).items()}
            print(label,{k:round(v["transition_p95_deg"],2) for k,v in rows.items()},flush=True)
            results[label] = rows
    report=dict(scope="Offline CPU simulation using recorded nominal board token proposals on separate held-out clips, and original transmitted references on the scored session. Timing remains fixed. Online reach outcomes are outside this replay's scope.",
                variants={k:dict(zip(("release_ticks","onset_ticks","state_aware","quiet_confirm_ticks","residual_fade"),v))
                          for k,v in variants.items()},
                calibration_labels=calibration_labels,frozen_variant=winner,
                selection="Minimum worst calibration "+("full-run joint jump" if debounce else "transition joint-step p95")
                          +" above the 0.50 m pelvis floor",
                measured=results)
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--turns-root",type=Path,default=TURN_ROOT)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--bundle",type=Path)
    parser.add_argument("--board",type=Path)
    parser.add_argument("--calibration",nargs="+")
    parser.add_argument("--debounce",action="store_true")
    args=parser.parse_args()
    if args.archive:
        run_calibration(args.archive,args.bundle,args.out,args.debounce)
    elif args.board:
        input_archive(args.board,args.calibration,args.baseline,args.turns_root,args.out)
    else:
        result=audit(args.baseline,args.native,args.turns_root)
        args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
