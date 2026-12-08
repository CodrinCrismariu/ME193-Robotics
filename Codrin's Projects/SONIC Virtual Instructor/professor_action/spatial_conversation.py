"""Run complete digital questions, answers and listening intervals in a single G1 simulation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import soundfile as sf

from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from head_display.reach_clock import spoken_cue
from head_display.speech_activity import samples_mask
from head_display.spatial_action import SpatialAction
from head_display.spatial_reach import SpatialReach
from head_display.token_runtime import TokenPolicy
from professor_action.spatial_turn import language_model, score_recording, speech_prior, timeline
from sonic import ASSETS, G1Simulation, session
from speech_features import Meaning


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_audio(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Audio hash differs from its receipt: {path.name}")


def ticks(seconds):
    # The action generator emits four consecutive G1 states every 80 ms.
    return 4 * math.ceil(seconds * 12.5)


def listening(state, length):
    return state.predict(np.zeros((length // 4, 394), "f4"), quiet_reference=True)


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if len(args.turn) != len(args.case):
        raise ValueError("A scoring case is required for each turn")
    rng = np.random.default_rng(193)
    policy, semantic = TokenPolicy(args.nominal), Meaning(threads=1)
    parser = language_model(args.language)
    body, encoder = SpatialReach(args.motion), session("model_encoder")
    plans, overlays, pieces, occupancy, history = [], [], [], [], None
    cursor = 0
    for i, (folder, case) in enumerate(zip(args.turn, args.case)):
        voice, question = read(folder/"voice.json"), read(folder/"question.json")
        check_audio(folder/"voice.wav", voice["output_sha256"])
        check_audio(folder/"question.wav", question["wav_sha256"])
        transcript = question["whisper"]["transcript"]
        if transcript != voice["prompt"]:
            raise ValueError("The transcribed question differs from the tutor input")
        state = policy.start(rng)
        if history is not None:
            state.resume(history)
        # The two independently timed CPU stages determine the replay schedule.
        # The synthetic WAV includes the codec's own leading silence.
        asr = question["whisper"]["recognized_wall_s"]
        synthesis = max(0., voice["first_audible_pcm_generated_s"]-voice["wav_first_audible_s"])
        before_reply = ticks(question["duration_s"]+asr+synthesis)
        interturn = ticks(args.interturn) if i else 0
        question_tick = cursor + interturn
        reply_tick = question_tick + before_reply
        pieces.append(listening(state, reply_tick - cursor))
        occupancy.append(np.zeros(reply_tick - cursor, dtype=bool))
        parsed = parser.parse(transcript)
        clips, words = timeline(voice)
        cue = spoken_cue(parser, parsed, clips, words)
        prior = speech_prior(folder/"voice.wav", voice, parsed, args.nominal, args.out,
                             state=state, meaning=semantic, finish=False)
        audio_ticks = ticks(voice["seconds"])
        pcm, rate = sf.read(folder/"voice.wav", dtype="float32")
        mask = samples_mask(pcm, rate)
        if len(mask) > audio_ticks:
            raise ValueError("Professor PCM exceeds its recorded duration")
        occupancy.append(np.pad(mask, (0, audio_ticks-len(mask))))
        if len(prior) > audio_ticks:
            raise ValueError("Speech movement exceeds the audio block clock")
        pieces.append(prior)
        if len(prior) < audio_ticks:
            pieces.append(listening(state, audio_ticks-len(prior)))
        cursor = reply_tick + audio_ticks
        history = state.snapshot()
        plans.append(dict(case=case, folder=folder.name, question=transcript, reply=voice["reply"],
            question_start_s=question_tick/50, question_duration_s=question["duration_s"],
            response_start_s=reply_tick/50, response_duration_s=voice["seconds"],
            measured_asr_s=asr, measured_first_audible_callback_s=voice["first_audible_pcm_generated_s"],
            voice_sha256=voice["output_sha256"], question_sha256=question["wav_sha256"], cue=cue,
            goal=parsed["goals"]))
        overlays.append(SpatialAction(body, encoder, parsed["goals"], cue["start_s"] if cue else None))
    tail = ticks(5.)
    pieces.append(listening(state, tail))
    occupancy.append(np.zeros(tail, dtype=bool))
    nominal = np.concatenate(pieces)
    speaking = np.concatenate(occupancy)
    if len(nominal) != cursor + tail:
        raise ValueError("Noncontinuous motion timeline")
    model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    sim = G1Simulation(model, session("model_decoder"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    decoder = ort.InferenceSession(str(args.nominal/"state-decoder.onnx"), options, providers=["CPUExecutionProvider"])
    control = ListeningControl(getattr(args,"listening_model",None) or args.nominal)
    response_ticks = np.array([round(p["response_start_s"]*50) for p in plans])
    poses = [sim.data.qpos.copy()]
    references = []
    prev = np.zeros(64, "f4")
    velocity = prev.copy()
    times = np.arange(len(nominal))/50.
    next_update = 0
    cache_start = 0
    for i, when in enumerate(times):
        index = int(np.searchsorted(response_ticks, i, side="right"))-1
        turn = plans[max(0,index)]
        local = when-turn["response_start_s"]
        data = sim.data
        measured = body_state(data.qpos[7:],data.qvel[6:],data.qpos[3:7],data.qvel[3:6])
        if speaking[i] and (not i or not speaking[i-1] or i >= next_update):
            block = nominal[i:i+4]
            block = np.pad(block, ((0,4-len(block)),(0,0)), mode="edge")
            feed = dict(body=measured[None], previous=prev[None], velocity=velocity[None],
                        proposal=block[None].astype("f4"), quiet=np.zeros((1,1),"f4"),
                        available=np.array([[i>0]], "f4"))
            frames = decoder.run(["frames"], feed)[0][0]
            cache_start, next_update = i, i+4
        ref = np.clip(np.rint(16*frames[i-cache_start]),-16,15).astype("f4")/16 if speaking[i] else control.rest
        orientation = sim.orientation()
        if index >= 0:
            overlay = overlays[index]
            cue = turn["cue"]
            if cue and local < cue["start_s"] <= local+.02:
                overlay.prepare(data.qpos[7:])
            if speaking[i]:
                ref = overlay.step(local, ref, data.qpos[7:], data.qvel[6:], orientation)
            else:
                overlay.silence(local, ended=local >= turn["response_duration_s"])
        ref = control.apply(ref, speaking[i], measured)
        sim.step(ref, orientation)
        velocity = ref-prev
        prev = ref
        poses.append(data.qpos.copy())
        references.append(ref)
    poses = np.asarray(poses)
    if not np.isfinite(poses).all():
        raise ValueError("The continuous simulation diverged")
    for i, (turn, overlay) in enumerate(zip(plans, overlays)):
        start = response_ticks[i]
        stop = round(plans[i+1]["question_start_s"]*50) if i+1<len(plans) else len(times)
        turn.update(overlay.metrics())
        turn["evaluation"] = score_recording(turn["case"],turn["question"],poses[start:stop+1],
            times[start:stop]-start/50.,model,args.motion,turn["cue"])
        boundary = round(turn["question_start_s"]*50)
        turn["first_tick_joint_step_deg"] = float(np.rad2deg(np.abs(poses[boundary+1,7:]-poses[boundary,7:])).max())
    np.savez_compressed(args.out/"trace.npz",poses=poses.astype("f4"),
        references=np.asarray(references,"f4"),time=times.astype("f4"),speaking=speaking,fps=50)
    result = dict(turns=plans, physics_hz=50, simulator_instances=1, physics_ticks=len(times),
        duration_s=len(times)/50., min_pelvis_m=float(poses[:,2].min()),
        max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0))).max()),
        interturn_pause_s=args.interturn, final_listening_s=tail/50,
        listening_model="fine-tuned" if control.model is not None else "native standing reference",
        clock="Question playback, independently timed warm ASR and tutor/TTS stages, response PCM, and one continuous 50 Hz G1 rollout")
    (args.out/"timeline.json").write_text(json.dumps(result,indent=2))
    print(json.dumps([(p["case"],p["selected"],p["evaluation"]["hold_s"]) for p in plans]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("language", "motion", "nominal", "out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--turn", type=Path, action="append", required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--interturn", type=float, default=1.)
    parser.add_argument("--listening-model", type=Path)
    main(parser.parse_args())
