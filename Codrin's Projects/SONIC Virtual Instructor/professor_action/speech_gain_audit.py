"""Closed-loop gain ablation on archived speech proposals, with recorded guide protection."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from professor_action.arm_anchor_audit import V1_SHA
from professor_action.joint_brake_audit import CALIBRATION, HOLDOUT
from professor_action.silence_audit import kinematics, read, spans
from professor_action.speech_restart_audit import native_tokens
from sonic import ASSETS, G1Simulation, session


GAINS = (1., .9, .8, .7)


def policy_receipt(board,out):
    plans={}
    for label in (*CALIBRATION,*HOLDOUT):
        root=board/label
        p=read(root/"presentation.json")
        parts={item["part"]:item for item in p["browser"]}
        first=parts[0]["start"]
        report=p["result"]["motion_generation"]
        onsets=[]
        for guide in root.glob("[0-9]*/guided-starts.json"):
            part=int(guide.parent.name)
            for row in read(guide):
                at=1+parts[part]["start"]-first+row["local_s"]
                onsets.append(dict(ref_part=part,family=row["family"],clock_tick=round(at*50)))
        if len(onsets)!=len(report["guided_stages"]):
            raise ValueError(f"Missing stage provenance for {label}")
        kind=("Explanation with recorded guided demonstration" if label=="handshake"
              else "Movement request without a generated action or archived guided cue")
        plans[label]=dict(classification=kind,plan_generated=report["plan_generated"],onsets=onsets)
    out.write_text(json.dumps(plans,indent=2)+"\n",encoding="utf8")


def simulate(model,decoder,feedback,bundle,refs,voiced,protected,gain):
    sim=G1Simulation(model,decoder)
    listener=ListeningControl(bundle)
    assert listener.model is not None and not listener.uses_handoff
    listener.anchor_model=None
    listener.coast_ticks,listener.reentry_ticks=2,12
    poses=[sim.data.qpos.copy()]
    last=np.zeros(64,"f4")
    velocity=last.copy()
    cache_start=0
    for i,speaking in enumerate(voiced):
        d=sim.data
        state=body_state(d.qpos[7:],d.qvel[6:],d.qpos[3:7],d.qvel[3:6])
        proposed=listener.rest
        if speaking:
            if not i or not voiced[i-1] or i-cache_start>=4:
                block=refs[i:i+4]
                block=np.pad(block,((0,4-len(block)),(0,0)),mode="edge")
                feed=dict(body=state[None],previous=last[None],velocity=velocity[None],
                          proposal=block[None],quiet=np.zeros((1,1),"f4"),
                          available=np.array([[i>0]],"f4"))
                cache=native_tokens(feedback.run(["frames"],feed)[0][0])
                cache_start=i
            proposed=cache[i-cache_start]
            if gain!=1 and not protected[i]:
                proposed=native_tokens(listener.rest+gain*(proposed-listener.rest))
        reference=listener.apply(proposed,speaking,state)
        sim.step(reference)
        velocity,last=reference-last,reference.copy()
        poses.append(sim.data.qpos.copy())
    return np.asarray(poses)


def measure(poses,voiced,protected):
    pos,rot,_,ground=kinematics(poses)
    wrists=pos["wrist_torso"]
    distance=np.linalg.norm(np.diff(wrists,axis=0),axis=2)
    palm=np.linalg.norm(np.diff(pos["palm_surface_world"],axis=0),axis=2).max(axis=1)*50
    foot=np.linalg.norm(np.diff(pos["feet_world"],axis=0),axis=2).max(axis=1)*50
    joint=np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0))).max(axis=1)

    def summary(mask):
        if not mask.any():
            return None
        fields={"palm_m_s":palm,"foot_m_s":foot,"joint_step_deg":joint}
        return dict(ticks=int(mask.sum()),**{
                    key:dict(p95=float(np.quantile(x[mask],.95)),max=float(x[mask].max()))
                    for key,x in fields.items()})

    release,settled=np.zeros(len(voiced),bool),np.zeros(len(voiced),bool)
    cuts=[]
    for a,b in spans(~voiced):
        a,b=int(a),int(b)
        if a:
            stop=min(b,a+24)
            release[a:stop]=True
            cuts.append(dict(start_s=a/50,end_s=b/50,inside_reply=b<len(voiced),
                protected=bool(protected[a:stop].any()),max_joint_step_deg=float(joint[a:stop].max()),
                p95_joint_step_deg=float(np.quantile(joint[a:stop],.95)),peak_palm_m_s=float(palm[a:stop].max())))
        settled[min(b,a+24):b]=True
    unsupported=max((b-a for a,b in spans(~ground[1:].any(axis=1))),default=0)/50
    return dict(immediate_quiet=summary(release),ordinary_immediate_quiet=summary(release&~protected),
        settled_quiet=summary(settled),ordinary_settled_quiet=summary(settled&~protected),
        ordinary_speech=summary(voiced&~protected),protected_stage=summary(protected),
        internal_quiet_cuts=cuts,whole_trace=summary(np.ones(len(voiced),bool)),
        wrist_path_by_hand_m=distance[voiced&~protected].sum(axis=0).tolist(),
        min_pelvis_m=float(poses[:,2].min()),
        max_torso_tilt_deg=float(np.rad2deg(np.arccos(np.clip(rot[:,2,2],-1,1))).max()),
        longest_no_foot_contact_s=unsupported),wrists


def eligible(development,gain):
    pairs=[(rows[str(gain)],rows["1.0"]) for rows in development.values()]
    br=lambda x:x["ordinary_immediate_quiet"]["joint_step_deg"]
    ratios=[br(a)["p95"]/br(b)["p95"] for a,b in pairs]
    release_ok=sum(x<1 for x in ratios)>=2 and np.median(ratios)<1 and all(br(a)["max"]<=1.10*br(b)["max"] for a,b in pairs)
    gestures=all(a["wrist_path_min_relative"]>=.7 for a,b in pairs)
    stable=all(a["min_pelvis_m"]>=max(.5,b["min_pelvis_m"]-.02)
        and a["max_torso_tilt_deg"]<=b["max_torso_tilt_deg"]+5
        and a["longest_no_foot_contact_s"]<=b["longest_no_foot_contact_s"]+.06 for a,b in pairs)
    settled=all(all(a["settled_quiet"][key]["p95"]<=1.1*b["settled_quiet"][key]["p95"]+.005
                    for key in ("palm_m_s","foot_m_s")) for a,b in pairs)
    cue=all(a["matched_cue_motion"] is None or
            (a["matched_cue_motion"]["endpoint_wrist_difference_m"]<=.08
             and a["matched_cue_motion"]["at_baseline_peak_wrist_difference_m"]<=.08
             and a["matched_cue_motion"]["wrist_excursion_min_relative"]>=.7) for a,b in pairs)
    return dict(passed=bool(release_ok and gestures and stable and settled and cue),
        median_release_p95_ratio=float(np.median(ratios)),release_ok=bool(release_ok),gesture_ok=gestures,
        stability_ok=stable,settled_ok=settled,protected_motion_ok=cue)


def run(archive,policy,bundle,decoder_file,out):
    digest=hashlib.sha256((bundle/"listening-stop.onnx").read_bytes()).hexdigest()
    if digest!=V1_SHA:
        raise ValueError("Expected the previously selected v1 quiet head")
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    robot=session("model_decoder")
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    feedback=ort.InferenceSession(str(decoder_file),opts,providers=["CPUExecutionProvider"])
    guidance=read(policy)
    with np.load(archive,allow_pickle=False) as data:
        def compare(label,gains):
            refs,voiced=[data[f"{label}:{key}"] for key in ("tokens","speaking")]
            protected=np.zeros(len(voiced),bool)
            onsets=guidance[label]["onsets"]
            if onsets:
                start=min(row["clock_tick"] for row in onsets)
                protected[start:]=True
            rows={}
            for g in gains:
                poses=simulate(model,robot,feedback,bundle,refs,voiced,protected,g)
                stats,wrists=measure(poses,voiced,protected)
                path=np.asarray(stats["wrist_path_by_hand_m"])
                if g==1:
                    baseline=path
                    if onsets:
                        baseline_wrist=wrists[start:]
                stats["wrist_path_min_relative"]=float(np.min(path/np.maximum(baseline,1.e-8)))
                cue=None
                if onsets:
                    current=wrists[start:]
                    excursion=np.linalg.norm(current-current[0],axis=2).max(axis=0)
                    baseline_excursion=np.linalg.norm(baseline_wrist-baseline_wrist[0],axis=2)
                    reference=baseline_excursion.max(axis=0)
                    peak=baseline_excursion.argmax(axis=0)
                    hands=np.arange(2)
                    cue=dict(protected_start_s=start/50,endpoint_wrist_difference_m=float(
                        np.linalg.norm(current[-1]-baseline_wrist[-1],axis=1).max()),
                        at_baseline_peak_wrist_difference_m=float(np.max(np.linalg.norm(
                            current[peak,hands]-baseline_wrist[peak,hands],axis=1))),
                        matched_wrist_position_p95_m=float(np.quantile(
                            np.linalg.norm(current-baseline_wrist,axis=2).max(axis=1),.95)),
                        wrist_excursion_min_relative=float(np.min(excursion/np.maximum(reference,1.e-8))))
                stats["matched_cue_motion"]=cue
                rows[str(g)]=stats
            print(label,{n:(round(v["ordinary_immediate_quiet"]["joint_step_deg"]["p95"],3),
                            round(v["wrist_path_min_relative"],3),round(v["min_pelvis_m"],3))
                         for n,v in rows.items()},flush=True)
            return rows
        development={label:compare(label,GAINS) for label in CALIBRATION}
        decisions={str(g):eligible(development,g) for g in GAINS[1:]}
        passed=[g for g,row in decisions.items() if row["passed"]]
        selected=min(passed,key=lambda g:decisions[g]["median_release_p95_ratio"]) if passed else None
        print("Development",decisions,"selected",selected,flush=True)
        holdout={label:compare(label,(1.,float(selected))) for label in HOLDOUT} if selected else {}
    report=dict(v1_sha256=digest,clock_hz=50,holdout_gain=selected,
        placement="After the measured-body state decoder produces native FSQ proposals, before the v1 listener applies its 2-tick quiet qualification and 12-tick voiced restart. Only voiced, unprotected ticks receive scaling.",
        expression="Pelvis-independent torso-relative wrist path, each hand at least 70% of its own matched baseline.",
        policy="Protection starts at the first archived guided stage and continues through the turn because the exact guide stop was absent. Movement requests with plan_generated=false are unprotected and reported separately.",
        cue_measure="Matched physical wrist excursion, position at baseline reach peaks and endpoint during the protected guide. The handshake recording supplies no external contact target.",
        guidance=guidance,development=development,gates=decisions,holdout=holdout)
    out.write_text(json.dumps(report,separators=(",",":"))+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("board","archive","policy","bundle","state-decoder","out"):
        parser.add_argument(f"--{name}",type=Path,required=name=="out")
    args=parser.parse_args()
    if args.board:
        policy_receipt(args.board,args.out)
    else:
        run(args.archive,args.policy,args.bundle,args.state_decoder,args.out)
