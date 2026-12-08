"""Matched no-lead and bounded-PCM anticipatory stop replay of three development turns."""
import argparse
from pathlib import Path
import hashlib
import json

import mujoco
import numpy as np
import soundfile as sf

from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from head_display.speech_activity import samples_mask
from professor_action.quiet_rollouts import grid, session
from professor_action.silence_audit import kinematics, spans
from sonic import ASSETS, G1Simulation

ROOT=Path("reports/anticipatory-stop-v1")
VOICE=Path("checkpoints/professor-action/state-native")
LISTENER=Path("checkpoints/listening-calibrated-v1")
LEADS=(0,8,16,24)
PRE=80
TAIL=150


def plans(root,rest,terminal=False):
    audio,rate=sf.read(root/"voice.wav",dtype="int16")
    cuts=json.loads((root/"face.json").read_text(encoding="utf8"))["phrase_cuts"]
    moves=[np.load(root/str(i)/"sonic-tokens.npy",allow_pickle=False) for i in range(len(cuts))]
    full=np.load(root/"sonic-tokens.npy",allow_pickle=False)
    if not np.array_equal(np.concatenate(moves),full):
        raise ValueError("Phrase proposals differ from the exact capture stream")
    speech=samples_mask(audio,rate)
    starts=np.flatnonzero(np.diff(np.r_[False,speech,False].astype(int))).reshape(-1,2)
    available=np.rint(np.asarray([(a,b) for _,a,b in cuts])*rate).astype(int)
    eligible=[]
    for left,right in spans(~speech):
        if (right-left>=20 and left>0 and any(a<=round(left*rate/50) and round((left+20)*rate/50)<=b
                                             for a,b in available)):
            onset=next((int(a) for a,b in starts if b==left),None)
            if onset is not None:
                eligible.append((left,right,onset))
    if terminal:
        a,b=(int(x) for x in starts[-1])
        eligible=[(b,len(speech)+TAIL,a)]
    proposal=np.tile(rest[None],(PRE+len(speech)+TAIL,1))
    sample=(np.arange(len(speech))+.5)*rate/50
    cuts_at=available[:,1]
    parts=np.searchsorted(cuts_at,sample,side="right").clip(0,len(cuts)-1)
    for i,(a,b) in enumerate(available):
        ticks=np.flatnonzero(parts==i)
        if not len(ticks):
            continue
        cap=min(len(moves[i]),round((b-a)*50/rate))
        frame=np.floor((sample[ticks]-a)*50/rate).astype(int).clip(0,cap-1)
        proposal[PRE+ticks]=moves[i][frame]
    masks={}
    native=np.r_[np.zeros(PRE,bool),speech,np.zeros(TAIL,bool)]
    for lead in LEADS:
        modified=native.copy()
        if lead:
            for left,_,onset in eligible:
                # Preserve the first 0.20 s and all short voiced runs.
                head=max(onset+10,left-lead)+PRE
                modified[head:left+PRE]=False
        masks[lead]=modified
    meta=dict(audio_sha256=hashlib.sha256((root/"voice.wav").read_bytes()).hexdigest(),
              proposal_sha256=hashlib.sha256((root/"sonic-tokens.npy").read_bytes()).hexdigest(),
              longest_in_pcm_quiet_s=max((b-a)/50 for a,b in spans(~speech)),
              eligible_quiet_runs=len(eligible),audio_seconds=len(audio)/rate,
              final_audible_end_s=float(starts[-1,1])/50)
    return native,proposal,masks,meta


def replay(model,sonic,decoder,speaking,proposal):
    control=ListeningControl(LISTENER)
    sim=G1Simulation(model,sonic)
    previous=control.rest.copy()
    velocity=np.zeros(64,"f4")
    poses=[sim.data.qpos.copy()]
    issued=[]
    for i,audible in enumerate(speaking):
        p,v=sim.data.qpos,sim.data.qvel
        body=body_state(p[7:],v[6:],p[3:7],v[3:6])
        if audible:
            if i==0 or not speaking[i-1] or i-start>=4:
                start=i
                block=proposal[i:i+4]
                feed=dict(body=body[None],previous=previous[None],velocity=velocity[None],
                          proposal=block[None],quiet=np.zeros((1,1),"f4"),available=np.ones((1,1),"f4"))
                decoded=grid(decoder.run(["frames"],feed)[0][0])
            token=control.apply(decoded[i-start],True,body)
        else:
            token=control.apply(control.rest,False,body)
        sim.step(token)
        poses.append(sim.data.qpos.copy())
        issued.append(token.copy())
        velocity=token-previous
        previous=token.copy()
    return np.asarray(poses),np.asarray(issued)


def metric(positions,refs,native,active):
    points,*_=kinematics(positions)
    palm=np.linalg.norm(np.diff(points["palm_surface_torso"],axis=0),axis=2).max(1)*50
    joints=np.rad2deg(np.abs(np.diff(positions[:,7:],axis=0))).max(1)
    in_score=np.arange(len(native))>=PRE
    entries=[np.arange(a,min(a+24,b)) for a,b in spans(~native) if a>=PRE]
    entry=np.concatenate(entries)
    retention=int((active & native).sum())
    audible=np.flatnonzero(native)
    peak=int(audible[np.argmax(palm[audible])])
    endpoint=audible[-1]+1
    last_voiced=native&(np.arange(len(native))>=endpoint-30)&(np.arange(len(native))<endpoint)
    scheduled=np.arange(max(PRE,endpoint-24),min(len(native),endpoint+24))
    quiet_tail=np.arange(min(len(native),endpoint+50),len(native))
    return dict(quiet_joint_cap_deg_tick=float(joints[in_score&~native].max()),
                early_quiet_joint_cap_deg_tick=float(joints[entry].max()),
                quiet_palm_p95_m_s=float(np.quantile(palm[in_score&~native],.95)),
                quiet_palm_peak_m_s=float(palm[in_score&~native].max()),
                terminal_boundary_joint_cap_deg_tick=float(joints[scheduled].max()),
                terminal_tail_palm_p95_m_s=float(np.quantile(palm[quiet_tail],.95)),
                final_point_four_quiet_palm_peak_m_s=float(palm[endpoint:endpoint+20].max()),
                final_voiced_travel_m=float(palm[last_voiced].sum()/50),
                voiced_palm_travel_m=float(palm[native].sum()/50),
                voiced_reference_sha256=hashlib.sha256(refs[native].tobytes()).hexdigest(),
                pose_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),
                voiced_ticks_retained=retention,voiced_ticks_total=int(native.sum()),
                voiced_peak_gesture_s=(peak-PRE)/50,min_pelvis_m=float(positions[:,2].min()))


def run(terminal):
    robot=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    sonic=session(ASSETS/"model_decoder.onnx")
    decoder=session(VOICE/"state-decoder.onnx")
    references=ListeningControl(LISTENER).rest
    result={}
    for name in ("handshake","behind-2","crown-2"):
        source,prototype,schedules,meta=plans(ROOT/"captures"/name,references,terminal)
        copy={}
        observed={}
        for lead,active in schedules.items():
            key=active.tobytes()
            if key not in copy:
                copy[key]=metric(*replay(robot,sonic,decoder,active,prototype),source,active)
            observed[f"{lead/50:.2f}"]=copy[key]
        result[name]=dict(**meta,distinct_controller_inputs=len(copy),variants=observed)
    note=dict(bundle=str(LISTENER),pre_roll_s=PRE/50,post_reply_s=TAIL/50,
              context="explicit committed last PCM part plus scheduled 3s tail" if terminal else "bounded in-phrase PCM only",
              minimum_committed_quiet_s=.4,lead_s=[k/50 for k in LEADS],results=result)
    (ROOT/("terminal-replay.json" if terminal else "paired-replay.json")).write_text(json.dumps(note,indent=2))
    for name,value in result.items():
        variants=value.pop("variants")
        print(name,value,"baseline",variants["0.00"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--terminal",action="store_true")
    run(p.parse_args().terminal)

