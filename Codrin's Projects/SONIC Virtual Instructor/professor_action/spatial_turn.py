"""Play a fresh text, professor WAV and learned spatial action through the local G1 simulator."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import soundfile as sf

from head_display.contact_language import ContactLanguage
from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from head_display.reach_clock import spoken_cue
from head_display.speech_activity import samples_mask
from head_display.spatial_action import SpatialAction
from head_display.spatial_reach import SpatialReach
from head_display.token_runtime import TokenPolicy
from sonic import ASSETS,G1Simulation,session
from speech_features import Meaning,acoustic,estimate_words,waveform


def language_model(folder, binding=None):
    if binding is None:
        return ContactLanguage(folder)
    from head_display.binding_language import BindingLanguage
    return BindingLanguage(folder, binding)


def score_recording(case, prompt, poses, clock, robot, bundle, cue):
    from professor_action.contact_protocol import NEW
    from professor_action.reach_transfer import TransferMetric, hold

    expected_prompt, relation = NEW[case]
    if expected_prompt != prompt or not isinstance(relation, tuple):
        raise ValueError("Selected evaluation case does not match the recorded contact instruction")
    metric = TransferMetric(robot, bundle)
    # Pose zero precedes the first control tick. Each subsequent pose is measured
    # after the driven robot has completed that tick.
    after = clock + .02
    points = metric.points(poses[1:])
    margin = metric.margin(points, relation)
    relevant = after >= (cue["start_s"] if cue else 0.)
    inside = relevant & (margin >= 0)
    palms = [metric.names["left_palm"], metric.names["right_palm"]]
    speed = np.linalg.norm(np.diff(points[:, palms], axis=0), axis=-1) * 50
    return dict(case=case, expected_relation=relation, hold_s=hold(margin[relevant], 50),
                max_margin_m=float(margin[relevant].max()),
                first_inside_s=float(after[inside][0]) if np.any(inside) else None,
                first_280ms_hold_s=next((float(after[i]) for i in np.flatnonzero(inside)
                                         if i+14 <= len(after) and inside[i:i+14].all()), None),
                wrist_mean_speed_m_s=speed[after[1:] >= 0].mean(axis=0).tolist())


def timeline(voice):
    words=[];clips=[]
    for phrase in voice["phrases"]:
        start=phrase["source_start_s"]
        clips.append(dict(start_s=start,end_s=start+phrase["seconds"]))
        for w in phrase["words"]:
            if w["start_s"]<start-.002 or w["end_s"]>start+phrase["seconds"]+.002:
                raise ValueError("Expected word times in the original WAV clock")
            words.append(dict(word=w["word"],start_s=w["start_s"],end_s=w["end_s"],
                              source=w.get("source",phrase["word_timing_source"])))
    return clips,words


def speech_prior(wav,voice,parsed,folder,out,state=None,meaning=None,finish=True):
    if meaning is None:
        meaning=Meaning(threads=1)
    if state is None:
        state=TokenPolicy(folder).start(np.random.default_rng(193))
    if (parsed["goals"] or {}).get("intent")=="legacy":state.condition(voice["prompt"],meaning)
    wave=waveform(wav)
    mask = None
    if state.policy.pcm_history:
        pcm, rate = sf.read(wav, dtype="float32")
        mask = samples_mask(pcm,rate)
    ticks=np.arange(int(np.ceil(voice["seconds"]*12.5)))/12.5
    output=[]
    for phrase in voice["phrases"]:
        start=phrase["source_start_s"]
        part=ticks[(ticks>=start)&(ticks<start+phrase["seconds"])]
        if not len(part):continue
        words=[(w["start_s"]-start,w["end_s"]-start,w["word"]) for w in phrase["words"]]
        if not words:words=estimate_words(phrase["text"],phrase["seconds"])
        if state.needs_cue():state.observe_words(words,meaning.encode(words),out)
        features=np.column_stack([meaning.frames(words,part-start),acoustic(wave,part,[(a+start,b+start,w) for a,b,w in words])])
        if mask is None:
            output.append(state.predict(features))
        else:
            output.append(state.predict_timed(features,mask,np.rint(part*50).astype(int)))
    if finish:
        output.append(state.settle())
    return np.concatenate(output)


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    wav=args.wav or args.voice.with_suffix(".wav")
    voice=json.loads(args.voice.read_text(encoding="utf8"))
    if hashlib.sha256(wav.read_bytes()).hexdigest()!=voice["output_sha256"]:
        raise ValueError("The captured professor WAV and timing metadata differ")
    parser=language_model(args.language, args.binding)
    parsed=parser.parse(voice["prompt"])
    clips,words=timeline(voice)
    threshold=json.loads(args.calibration.read_text())["calibration"]["threshold"]
    trigger=spoken_cue(parser,parsed,clips,words,threshold)
    proposal=speech_prior(wav,voice,parsed,args.nominal,args.out)
    sim=G1Simulation(mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml")),session("model_decoder"))
    overlay=SpatialAction(SpatialReach(args.motion),session("model_encoder"),parsed["goals"],trigger["start_s"] if trigger else None)
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    feedback=ort.InferenceSession(str(args.nominal/"state-decoder.onnx"),options,providers=["CPUExecutionProvider"])
    quiet=np.load(args.nominal/"listening.npy").reshape(-1,64)
    pre=60
    end=max(len(proposal)+25,round(((trigger["start_s"] if trigger else 0)+7.5)*50))
    clock=np.arange(-pre,end)/50.
    pcm, rate = sf.read(wav, dtype="float32")
    mask = samples_mask(pcm, rate)
    speaking = np.zeros(len(clock), dtype=bool)
    speaking[pre:pre+len(mask)] = mask
    control = ListeningControl(getattr(args,"listening_model",None) or args.nominal)
    cache_start = -4
    poses=[sim.data.qpos.copy()];refs=[];prev=np.zeros(64,"f4");velocity=prev.copy()
    planned=np.concatenate([np.repeat(quiet[:1],pre,axis=0),proposal,np.repeat(quiet[:1],end-len(proposal)+4,axis=0)])
    for i,t in enumerate(clock):
        data=sim.data
        # The robot may move for several seconds between phrase commitment and
        # the landmark word. Seed IK from the physical state just before onset.
        if trigger and t < trigger["start_s"] <= t + .02:
            overlay.prepare(data.qpos[7:])
        measured=body_state(data.qpos[7:],data.qvel[6:],data.qpos[3:7],data.qvel[3:6])
        if speaking[i] and (not i or not speaking[i-1] or i>=cache_start+4):
            frames=feedback.run(["frames"],dict(body=measured[None],previous=prev[None],velocity=velocity[None],
                         proposal=planned[None,i:i+4].astype("f4"),quiet=np.zeros((1,1),"f4"),
                         available=np.array([[i>0]],"f4")))[0][0]
            cache_start = i
        R=sim.orientation()
        if speaking[i]:
            nominal=np.clip(np.rint(16*frames[i-cache_start]),-16,15).astype("f4")/16
            proposal_token=overlay.step(t,nominal,data.qpos[7:],data.qvel[6:],R)
        else:
            overlay.silence(t, ended=t>=voice["seconds"])
            proposal_token=control.rest
        token=control.apply(proposal_token,speaking[i],measured)
        sim.step(token,R)
        velocity=token-prev;prev=token
        poses.append(data.qpos.copy());refs.append(token)
    poses=np.asarray(poses)
    if not np.isfinite(poses).all():raise ValueError("The G1 simulation diverged")
    np.savez_compressed(args.out/"trace.npz",poses=poses.astype("f4"),references=np.asarray(refs,"f4"),time=clock.astype("f4"),speaking=speaking,fps=50)
    result=dict(prompt=voice["prompt"],reply=voice["reply"],voice_sha256=voice["output_sha256"],parsed=parsed,
                cue=trigger,audio_start_tick=pre,physics="native SONIC ONNX + MuJoCo, 50 Hz",min_pelvis_m=float(poses[:,2].min()),
                max_joint_step_deg=float(np.rad2deg(np.max(np.abs(np.diff(poses[:,7:],axis=0))))),**overlay.metrics())
    if args.case:
        result["evaluation"] = score_recording(args.case, voice["prompt"], poses, clock, sim.model, args.motion, trigger)
    (args.out/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav", type=Path, help="Use audio with separately named word-alignment metadata.")
    p.add_argument("--case", help="Score this labeled holdout after the simulated rollout.")
    p.add_argument("--binding", type=Path, help="Use the alternate learned hand and landmark-side parser.")
    p.add_argument("--listening-model", type=Path)
    for name in ("voice","language","motion","nominal","calibration","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
