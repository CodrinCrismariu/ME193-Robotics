"""Compare a conditioned trajectory student against held contact fixtures in native G1 physics."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import onnxruntime as ort
import soundfile as sf

from head_display.contact_language import build_contacts
from head_display.listening_control import ListeningControl, standing_reference
from head_display.proprioception import state as body_state
from head_display.spatial_action import SpatialAction
from head_display.spatial_reach import ReachGeometry, SpatialReach
from head_display.speech_activity import samples_mask
from professor_action.contact_morphology import morphology
from professor_action.contact_protocol import NEW
from professor_action.reach_geometry import export as export_geometry
from professor_action.reach_transfer import TransferMetric, hold
from professor_action.spatial_turn import speech_prior, timeline
from sonic import ASSETS, FPS, G1Simulation, ROOT, session
from sonic_reference import ReferenceStream
from speech_features import Meaning, acoustic, waveform

VALIDATION = ROOT / "runs/professor-action/final-validation"
NOMINAL = ROOT / "checkpoints/professor-action/state-native"
HIP = "hip-back-new"
SHOULDER = "shoulder-mirror-new"
PAUSE_TICKS = 80
HORIZON = 14
STRIDE = 4
PRE = 60


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Fixture:
    label: str
    command: str
    clock: np.ndarray
    active: np.ndarray
    features: np.ndarray
    phases: list
    stages: list
    cue_at: float
    ends_at: float
    provenance: dict
    original: tuple | None = None
    pause_at: float | None = None


def near_frame(seconds):
    return int(np.ceil(seconds*FPS-1.e-7))


def make_speech(folder, scratch, semantic):
    wav = folder/"voice.wav"
    voice = read(folder/"voice.json")
    if sha(wav)!=voice["output_sha256"] or voice["prompt"]!=NEW[HIP][0]:
        raise ValueError("Expected the retained, exact hip reply fixture")
    clips, words = timeline(voice)
    anchor = next(w for w in words if w["word"].strip(".,!?;:").lower()=="hip")
    clause = next(c for c in clips if c["start_s"]<=anchor["start_s"]<c["end_s"])
    pcm, rate = sf.read(wav, dtype="int16")
    cut = round(clause["end_s"]*rate)
    silent = round(PAUSE_TICKS/FPS*rate)
    if pcm.ndim!=1 or not 0<cut<len(pcm) or clause["end_s"]<=anchor["end_s"]:
        raise ValueError("The hip cue must precede a pause between the retained phrases")
    inserted=np.concatenate([pcm[:cut],np.zeros(silent,dtype=pcm.dtype),pcm[cut:]])
    scratch_wav=scratch/"paused-reply.wav"
    sf.write(scratch_wav,inserted,rate,subtype="PCM_16")
    before,after=cut/rate,(cut+silent)/rate
    if any(w["start_s"]<before-.002 and w["end_s"]>before+.002 for w in words):
        raise ValueError("The chosen pause would split an aligned word")
    pause=after-before
    shifted=[(w["start_s"]+(pause if w["start_s"]>=before-.002 else 0.),
              w["end_s"]+(pause if w["start_s"]>=before-.002 else 0.),w["word"]) for w in words]
    secs=len(inserted)/rate
    clock=np.arange(near_frame(secs+2.))/FPS
    mask=samples_mask(inserted,rate)
    active=np.pad(mask,(0,len(clock)-len(mask)))
    feature_clock=clock[::STRIDE]
    coarse=np.column_stack((semantic.frames(shifted,feature_clock),acoustic(waveform(scratch_wav),feature_clock,shifted))).astype("f4")
    features=np.repeat(coarse,STRIDE,axis=0)[:len(clock)]
    features[~active]=0.
    phases=[("before_cue",0.,anchor["start_s"]),("approach_before_pause",anchor["start_s"],before),
            ("inserted_pause",before,after),("first_second_after_resume",after,min(secs,after+1.)),
            ("remaining_reply",min(secs,after+1.),secs),("post_reply_listening",secs,len(clock)/FPS)]
    return Fixture("retained_speech_with_deliberate_pause",voice["prompt"],clock,active,features,phases,
                   [(anchor["start_s"],HIP)],anchor["start_s"],secs,dict(original_voice_sha256=sha(wav),
                       paused_voice_sha256=sha(scratch_wav),audio_rate=rate,insert_before_sample=cut,
                       inserted_zero_samples=silent,inserted_pause_start_s=before,inserted_pause_end_s=after,
                       word=anchor["word"],word_start_s=anchor["start_s"],word_clock_source=anchor["source"]),
                   original=(wav,voice),pause_at=before)


def make_motion_only():
    command="Put one palm behind each hip joint, then tap your left shoulder with only your right hand, and return to standing."
    clock=np.arange(450)/FPS
    phases=[("first_contact",0.,3.2),("second_contact",3.2,6.4),("post_command_listening",6.4,9.)]
    return Fixture("motion_only_composition",command,clock,np.zeros(len(clock),bool),np.zeros((len(clock),394),"f4"),phases,
                   [(0.,HIP),(3.2,SHOULDER)],0.,6.4,dict(audio_samples=0,explicit_motion=True,
                       earlier_oracle_stage_offsets_s=[0.,3.2]))


def native_poses(fixture, start, body, goals):
    """External kinematic tracking target, separate from the three measured rollouts."""
    targets={}
    rows=np.repeat(start[None],len(fixture.clock),axis=0)
    prev=start.copy()
    phases=[]
    for i,(onset,key) in enumerate(fixture.stages):
        target,residual=body.solve(prev,goals[key]["contacts"])
        targets[key]=dict(ik_residual_m=float(residual),q=target)
        stop=fixture.stages[i+1][0] if i+1<len(fixture.stages) else fixture.ends_at
        window=(fixture.clock>=onset)&(fixture.clock<stop)
        # Reserve a neutral hold throughout the inserted PCM pause. The direct
        # target clock resumes at the same phase and never jumps ahead in that gap.
        time=fixture.clock[window]-onset
        if fixture.pause_at is not None:
            time=np.maximum(0.,time-np.clip(fixture.clock[window]-fixture.pause_at,0,PAUSE_TICKS/FPS))
        progress=np.clip(time/2.10,0,1)
        amount=progress**3*(10+progress*(-15+6*progress))
        rows[window]=prev+amount[:,None]*(target-prev)
        valid=fixture.clock[window]
        if len(valid):
            prev=rows[window][-1].copy()
        phases.append(dict(goal=key,approach_start_s=onset,last_target_reference_s=stop))
    tail=fixture.clock>=fixture.ends_at
    progress=np.clip((fixture.clock[tail]-fixture.ends_at)/1.1,0,1)
    amount=progress**3*(10+progress*(-15+6*progress))
    rows[tail]=prev+amount[:,None]*(start-prev)
    return rows,targets,phases


def instruction_embedding(semantic, command):
    words=[(0.,0.,word) for word in command.split()]
    embedding=semantic.encode(words).mean(axis=0)
    return (embedding/max(np.linalg.norm(embedding),1.e-8)).astype("f4")


def horizon_at(fixture,index):
    future=index+STRIDE*np.arange(HORIZON)
    valid=future<len(fixture.clock)
    features=np.zeros((HORIZON,394),"f4")
    active=np.zeros(HORIZON,"f4")
    features[valid]=fixture.features[future[valid]]
    blocks=future[:,None]+np.arange(STRIDE)
    in_range=blocks<len(fixture.active)
    active[:]=(fixture.active[np.minimum(blocks,len(fixture.active)-1)]&in_range).any(axis=1)
    # A single explicit command cue is provided to the student. Stage two of the
    # composed command is scored at the sealed checkpoint, independently of inference.
    start=near_frame(fixture.cue_at)
    cue=((future<=start)&(start<future+STRIDE)).astype("f4")
    return features,active,cue


def measured_body(sim):
    d=sim.data
    return body_state(d.qpos[7:],d.qvel[6:],d.qpos[3:7],d.qvel[3:6])


def warmup(sim, rest):
    for _ in range(PRE):
        sim.step(rest)
    return hashlib.sha256(np.r_[sim.data.qpos,sim.data.qvel,sim.last,np.concatenate([x.ravel() for x in sim.history])].tobytes()).hexdigest()


def old_nominal(fixture, nominal, scratch, semantic, goal, rest):
    output=np.repeat(rest[None],len(fixture.clock),axis=0)
    if fixture.original is None:
        return output
    wav,voice=fixture.original
    original=speech_prior(wav,voice,{"goals":goal},nominal,scratch,meaning=semantic,finish=False)
    time=fixture.clock.copy()
    inside=(time>=fixture.pause_at)&(time<fixture.pause_at+PAUSE_TICKS/FPS)
    time[time>=fixture.pause_at+PAUSE_TICKS/FPS]-=PAUSE_TICKS/FPS
    source=np.rint(time*FPS).astype(int)
    valid=(source>=0)&(source<len(original))&~inside
    output[valid]=original[source[valid]]
    return output


def run(fixture, variant, model, encoder, decoder, rest, nominal, semantic, geometry, goals, scratch,
        student=None, earlier=None, feedback=None, listener=None):
    sim=G1Simulation(model,decoder)
    common=warmup(sim,rest)
    body=sim.data
    poses=[body.qpos.copy()]
    refs=[]
    details={}
    if variant=="native_target":
        path,targets,phases=native_poses(fixture,body.qpos[7:].copy(),geometry,goals)
        yaw=np.arctan2(sim.orientation()[1,0],sim.orientation()[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        target_orientation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        refstream=ReferenceStream(path,target_orientation,encoder)
        details.update(planned_phases=phases,kinematic_target_residuals_m={key:row["ik_residual_m"] for key,row in targets.items()})
    if variant=="earlier_runtime":
        control=ListeningControl(listener)
        overlays=[SpatialAction(earlier,encoder,goals[key],onset) for onset,key in fixture.stages]
        proposals=old_nominal(fixture,nominal,scratch,semantic,goals[fixture.stages[0][1]],rest)
        previous=rest.copy();velocity=np.zeros_like(previous)
        cached_at=-4
    if variant=="conditioned_student":
        state=student.start(encoder)
        instruction=instruction_embedding(semantic,fixture.command)

    foot_ids=[model.body(side+"_ankle_roll_link").id for side in ("left","right")]
    floor=model.geom("floor").id
    for i,seconds in enumerate(fixture.clock):
        R=sim.orientation()
        if variant=="native_target":
            ref=refstream.token(i,R)
        elif variant=="earlier_runtime":
            measured=measured_body(sim)
            stage=max(0,np.searchsorted([s[0] for s in fixture.stages],seconds,side="right")-1)
            overlay=overlays[stage]
            moving=bool(fixture.active[i]) or (fixture.original is None and seconds<fixture.ends_at)
            previously_moving=i>0 and (fixture.active[i-1] or (fixture.original is None and fixture.clock[i-1]<fixture.ends_at))
            if moving:
                if not previously_moving or i>=cached_at+4:
                    block=proposals[i:i+4];block=np.pad(block,((0,4-len(block)),(0,0)),mode="edge")
                    frames=feedback.run(["frames"],dict(body=measured[None],previous=previous[None],velocity=velocity[None],
                        proposal=block[None],quiet=np.zeros((1,1),"f4"),available=np.ones((1,1),"f4")))[0][0]
                    frames=(np.clip(np.rint(frames*16),-16,15)/16).astype("f4");cached_at=i
                candidate=overlay.step(seconds,frames[i-cached_at],body.qpos[7:],body.qvel[6:],R)
            else:
                overlay.silence(seconds,ended=seconds>=fixture.ends_at)
                candidate=rest
            ref=control.apply(candidate,moving,measured)
            velocity=ref-previous;previous=ref.copy()
        else:
            features,active,cue=horizon_at(fixture,i)
            support=np.zeros(2,"f4")
            for contact in body.contact:
                if floor in (contact.geom1,contact.geom2):
                    other=contact.geom2 if contact.geom1==floor else contact.geom1
                    foot=model.geom_bodyid[other]
                    if foot in foot_ids:
                        support[foot_ids.index(foot)]=1.
            command = instruction if seconds>=fixture.cue_at-1.12 and seconds<fixture.ends_at else np.zeros_like(instruction)
            ref=state.step(measured_body(sim),features,command,active,bool(seconds>=fixture.ends_at),cue,
                           support=support,progress=seconds-fixture.cue_at)
        ref=np.asarray(ref,dtype="f4")
        if ref.shape!=(64,) or not np.isfinite(ref).all():
            raise ValueError(f"Invalid {variant} reference at tick {i}")
        sim.step(ref,R)
        poses.append(body.qpos.copy());refs.append(ref.copy())
    if variant=="earlier_runtime":
        details["overlays"]=[overlay.metrics() for overlay in overlays]
    return np.asarray(poses), np.asarray(refs), common,details


def score(poses, fixture, geometry, transfer, goals):
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite G1 physics trace")
    joints=np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0)))
    peak=np.unravel_index(int(joints.argmax()),joints.shape)
    ticks=fixture.clock+1/FPS
    points=transfer.points(poses[1:]);margins={}
    for _,key in fixture.stages:
        margins[key]=transfer.margin(points,NEW[key][1])
    phases={}
    for label,start,end in fixture.phases:
        mask=(ticks>start+1.e-7)&(ticks<=end+1.e-7)
        if not mask.any():
            continue
        branch=max(0,np.searchsorted([s[0] for s in fixture.stages],start,side="right")-1)
        key=fixture.stages[branch][1]
        hands,anchors,offsets=geometry.constraints(goals[key]["contacts"])
        target_error=np.linalg.norm(points[mask][:,hands]-points[mask][:,anchors]-offsets,axis=-1).max(axis=1)
        rel=margins[key][mask]
        inside=rel>=0
        phases[label]=dict(start_s=start,end_s=end,target=key,endpoint_error_m=float(target_error[-1]),
             best_error_m=float(target_error.min()),end_margin_m=float(rel[-1]),longest_target_hold_s=hold(rel,FPS),
             first_inside_s=float(ticks[mask][inside][0]) if inside.any() else None,
             max_joint_step_deg=float(joints[mask].max()),min_pelvis_m=float(poses[1:][mask,2].min()))
        if label=="inserted_pause":
            settled=mask&(ticks>=start+.48)
            if settled.any():
                phases[label]["settled_max_joint_step_deg"]=float(joints[settled].max())
                phases[label]["settled_max_pelvis_relative_palm_speed_m_s"]=float((np.linalg.norm(np.diff(points,axis=0),axis=-1)*FPS)[settled[1:]][:,hands].max())
    return dict(phases=phases,min_pelvis_m=float(poses[:,2].min()),max_joint_step_deg=float(joints[peak]),
                max_joint_step_tick=int(peak[0]),max_joint_step_index=int(peak[1]))


def student_checkpoint(args):
    if args.student_bundle is None:
        return None,"No trained trajectory bundle supplied"
    if args.student_training is None:
        return None,"Training receipt absent; a smoke model is not a conditioned action student"
    receipt=read(args.student_training)
    model=args.student_bundle/"trajectory.onnx"
    if receipt.get("conditioned_action_training") is not True or receipt.get("model_sha256")!=sha(model):
        raise ValueError("The student receipt must attest matching conditioned action weights")
    module=importlib.import_module(args.student_module)
    return module.TrajectoryPolicy(args.student_bundle),None


def main(args):
    args.out.parent.mkdir(parents=True,exist_ok=True)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    encoder,decoder=session("model_encoder"),session("model_decoder")
    semantic=Meaning(threads=1)
    rest=standing_reference(args.listener if args.listener else args.nominal)
    student,student_skip=student_checkpoint(args)
    earlier=SpatialReach(args.earlier) if args.earlier else None
    feedback=None
    if earlier:
        opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        feedback=ort.InferenceSession(str(args.nominal/"state-decoder.onnx"),opts,providers=["CPUExecutionProvider"])
    scene=ASSETS/"robot/scene.xml"
    morph=morphology(scene)
    goals={key:dict(mode="reach",intent="contact",contacts=build_contacts(NEW[key][1],morph),cue=None) for key in (HIP,SHOULDER)}
    with TemporaryDirectory(prefix="trajectory-eval-",dir=args.out.parent) as work:
        scratch=Path(work)
        geometry_file=args.geometry or (args.earlier/"robot-geometry.npz" if args.earlier else scratch/"robot-geometry.npz")
        if not geometry_file.is_file():
            if args.geometry or args.earlier:
                raise FileNotFoundError(geometry_file)
            export_geometry(geometry_file)
        geometry=ReachGeometry(geometry_file)
        metric_root=geometry_file.parent
        if geometry_file.name!="robot-geometry.npz":
            metric_root=scratch
            shutil.copyfile(geometry_file,scratch/"robot-geometry.npz")
        metric=TransferMetric(model,metric_root)
        result={}
        for fixture in (make_speech(args.voice,scratch,semantic),make_motion_only()):
            row=dict(command=fixture.command,fixture=fixture.provenance,source_cue_s=fixture.cue_at,
                     duration_s=len(fixture.clock)/FPS,models={})
            initials=[]
            for variant,reason in (("native_target",None),("earlier_runtime",None if earlier else "Earlier reach bundle not supplied"),
                                   ("conditioned_student",student_skip)):
                if reason:
                    row["models"][variant]=dict(status="not_run",reason=reason)
                    continue
                poses,refs,initial,details=run(fixture,variant,model,encoder,decoder,rest,args.nominal,semantic,geometry,
                    goals,scratch,student,earlier,feedback,args.listener or args.nominal)
                initials.append(initial)
                row["models"][variant]=dict(status="measured",**score(poses,fixture,geometry,metric,goals),
                                 emitted_reference_sha256=hashlib.sha256(refs.astype("<f4").tobytes()).hexdigest(),**details)
            if len(set(initials))!=1:
                raise ValueError("Compared controllers started from different physical states")
            row["matched_initial_state_sha256"]=initials[0]
            result[fixture.label]=row
    weights={name:sha(ASSETS/name) for name in ("model_encoder.onnx","model_decoder.onnx")}
    if student:
        weights.update({name:sha(args.student_bundle/name) for name in ("trajectory.onnx","trajectory.npz")})
    if earlier:
        weights.update({name:sha(args.earlier/name) for name in ("robot-geometry.npz","reach-curve.npz")})
        weights["state-decoder.onnx"]=sha(args.nominal/"state-decoder.onnx")
    report=dict(weights_sha256=weights,physics="Official native SONIC encoder and decoder with MuJoCo G1 at 50 Hz",
                native_target="Deterministic evaluator-solved Cartesian target poses tracked by the official SONIC stack",
                earlier_scope="Earlier policy receives the same goal and known cue. Its motion-only composed control receives two timed oracle subgoals.",
                student_scope="One instruction embedding and one cue; subgoal labels are evaluation-only. Motion-only has no voiced frames.",
                fixtures=result)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice",type=Path,default=VALIDATION/"hip-back-fresh-speech")
    parser.add_argument("--nominal",type=Path,default=NOMINAL)
    for name in ("earlier","geometry","listener","student-bundle","student-training"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--student-module",default="head_display.trajectory")
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
