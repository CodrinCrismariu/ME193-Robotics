"""Compare steady standing, archived co-speech diffusion and Kimodo in SONIC."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from concurrent.futures import Future
from tempfile import TemporaryDirectory
from threading import Event
import time

import numpy as np
import soundfile as sf


SEED = 193
FPS = 50
TAIL_TICKS = 100
WARMUP_TICKS = 60
ARCHIVED_GRAPHS = ("block-cond.onnx", "block-velocity.onnx", "block-pose.onnx")
CASE_PATHS = {
    "stereo-depth": "final-ten/depth",
    "measuring-rotation": "final-ten/encoder",
    "motor-feedback": "final-ten/feedback",
    "standing-drift": "final-ten/listen",
    "sensor-timestamps": "final-ten/timing",
    "gear-torque": "final-ten/torque",
    "marked-wheel": "voice-baseline/encoder",
    "sampling-time": "voice-baseline/timing",
    "feedback-long": "final-validation/board/long",
    "camera-disparity": "round1-ten-turns/depth",
    "sensor-order": "round1-ten-turns/timing",
    "gear-ratio": "recognizer-trial/torque",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def text_parts(cuts, duration):
    """Group adjacent retained phrase text, preserving the common audio clock."""
    groups = []
    begin = 0.0
    texts = []
    for text, _, end in cuts:
        if text.strip():
            texts.append(text.strip())
        if end - begin >= 5.0 and duration - end >= 2.0 and texts:
            groups.append((" ".join(texts), end - begin))
            begin = end
            texts = []
    if texts or not groups:
        groups.append((" ".join(texts), duration - begin))
    else:
        text, seconds = groups[-1]
        groups[-1] = (text, seconds + duration - begin)
    if len(groups) > 8 or any(not text or not 0.0 < sec <= 12.0 for text, sec in groups):
        raise ValueError("Expected up to eight aligned text groups of at most twelve seconds")
    return groups


def freeze(args):
    rows = []
    for index, (ident, rel) in enumerate(CASE_PATHS.items()):
        folder = args.source / rel
        audio = folder / "voice.wav"
        recorded = read(folder / "voice.json")
        face = read(folder / "face.json")
        presented = read(folder / "presentation.json")
        clock = sf.info(audio)
        checksum = digest(audio)
        if (clock.channels != 1 or not 0 < clock.duration <= 40 or
                checksum != face["source_sha256"] or checksum != recorded["output_sha256"]):
            raise ValueError(f"Audio does not match the retained word and face clock for {ident}")
        reply = recorded["spoken_text"]
        groups = text_parts(face["phrase_cuts"], clock.duration)
        request = dict(id=f"cospeech-{ident}", texts=[
            "A robot professor stands in place and talks with natural conversational hand gestures "
            "while saying: " + text for text, _ in groups
        ], seconds=[sec for _, sec in groups], seed=SEED+index, samples=1, steps=30)
        rows.append(dict(id=ident, source=rel, prompt=presented["heard"], reply=reply,
                         voice_sha256=checksum, backend=recorded["backend"], duration_s=clock.duration,
                         sample_rate=clock.samplerate, samples=clock.frames,
                         phrases=face["phrase_cuts"], kimodo=request))
    if len({row["voice_sha256"] for row in rows}) != 12:
        raise ValueError("Expected twelve distinct retained waveforms")
    write(args.output, dict(audio_provenance="Retained synthetic professor replies reused unchanged",
                           seed=SEED, cases=rows))


def restore_scales(checkpoint, output):
    """Restore this exact export. The archive omitted only the checkpoint's scales file."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["channels"] != 93:
        raise ValueError("Expected 64 native coordinates and all 29 G1 joints")
    np.savez(output, mean=state["weights"]["mean"].numpy(), scale=state["weights"]["scale"].numpy())


def diffusion_policy(graphs, scales, work):
    from head_display.block_runtime import BlockPolicy

    for name in ARCHIVED_GRAPHS:
        shutil.copyfile(graphs / name, work / name)
    shutil.copyfile(scales, work / "block-scales.npz")
    return BlockPolicy(work)


def diffusion_references(policy, meaning, audio, rate, phrases, ticks, seed, work,
                         pcm_activity=None, feature_report=None):
    state = policy.start(np.random.default_rng(seed))
    predict = state.predict
    if pcm_activity is not None:
        # The archived worker estimates word times locally. Supply the same all-zero
        # quiet feature pattern used for training when the actual PCM has no activity.
        feature_frame = 0

        def predict_while_playing(features, quiet_reference=False):
            nonlocal feature_frame
            values = features.copy()
            for j in range(len(values)):
                lo = feature_frame + 4*j
                if not pcm_activity[lo:lo+4].any():
                    feature_report["quiet_feature_rows"] += 1
                    feature_report["quiet_feature_rows_changed"] += int(np.any(values[j] != 0))
                    values[j] = 0
            feature_frame += 4*len(values)
            return predict(values, quiet_reference)

        state.predict = predict_while_playing
    finished = Future()
    finished.set_result(None)
    cancel = Event()
    segments = []
    for text, begin, end in phrases:
        first, last = round(rate * begin), round(rate * end)
        length = round(FPS * end) - round(FPS * begin)
        if length == 0:
            continue
        if pcm_activity is not None:
            feature_frame = round(FPS * begin)
        sf.write(work / "voice.wav", audio[first:last], rate, subtype="PCM_16")
        token = state.phrase(text, meaning, work, finished, lambda: None, cancel)
        indices = np.minimum(np.arange(length), len(token) - 1)
        segments.append(token[indices])
    frames = np.concatenate(segments)
    return frames[np.minimum(np.arange(ticks), len(frames) - 1)]


def pose_reference(path, duration, ticks, rest_pose, encoder):
    from scipy.spatial.transform import Rotation, Slerp
    from sonic_reference import reference_inputs
    from sonic import REST

    with np.load(path, allow_pickle=False) as source:
        poses, rate = source["qpos"], float(source["fps"])
    if (poses.ndim != 2 or poses.shape[1] != 36 or len(poses) < 2 or not
            np.isfinite(poses).all() or not 10 <= rate <= 120 or
            abs(len(poses) / rate - duration) > .3):
        raise ValueError(f"Invalid 36-channel G1 qpos or duration: {path}")
    source_t = np.arange(len(poses)) / rate
    target_t = np.minimum(np.arange(ticks) / FPS, source_t[-1])
    joints = np.stack([np.interp(target_t, source_t, q) for q in poses[:, 7:].T], axis=1)
    rotations = Slerp(source_t, Rotation.from_quat(poses[:, [4, 5, 6, 3]]))(target_t)
    # Align only initial heading with the shared standing state. Keep authored pitch and roll.
    begin = Rotation.from_quat(rest_pose[[4, 5, 6, 3]])
    yaw_source = rotations[0].as_euler("zyx")[0]
    yaw_current = begin.as_euler("zyx")[0]
    rotations = Rotation.from_euler("z", yaw_current - yaw_source) * rotations
    # Blend the stock pose from the measured standing heading at playback onset.
    intro = np.clip(np.arange(ticks) / 10.0, 0, 1)
    joints = REST + (joints - REST) * intro[:, None]
    rotations = (begin * Rotation.from_rotvec((begin.inv() * rotations).as_rotvec() * intro[:, None])).as_matrix()
    rows = reference_inputs(joints, rotations, np.arange(ticks))
    future = np.minimum(np.arange(ticks)[:, None] + 5 * np.arange(10), ticks - 1)

    def reference(index, measured):
        row = rows[index:index+1]
        row[0, 601:661] = (measured.T @ rotations[future[index], :, :2]).reshape(-1, 60)
        return encoder.run(["encoded_tokens"], {"obs_dict": row})[0][0]

    return reference


def generate_semtalk(args):
    from semtalk_motion import Performance, prepare_conditions

    cases = read(args.manifest)["cases"]
    inputs = []
    for case in cases:
        voice = args.source / case["source"] / "voice.wav"
        if digest(voice) != case["voice_sha256"]:
            raise ValueError(f"Source audio checksum mismatch: {case['id']}")
        inputs.append((case["reply"], voice))
    conditions = prepare_conditions(inputs)
    performance = Performance()
    for case, condition in zip(cases, conditions):
        started = time.monotonic()
        motion, details = performance.decode_condition(case["reply"], condition)
        folder = args.output / case["kimodo"]["id"]
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "smplx.npz", **motion)
        write(folder / "generated.json", dict(voice_sha256=case["voice_sha256"],
              word_timing=details["word_timing"], generate_seconds=time.monotonic()-started))
        print(case["id"], len(motion["poses"]), details["word_timing"], flush=True)


def retarget_semtalk(args):
    import mujoco
    from sonic import ASSETS
    from whole_body import WholeBodyRetarget

    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    retarget = WholeBodyRetarget(model)
    for case in read(args.manifest)["cases"]:
        started = time.monotonic()
        folder = args.output / case["kimodo"]["id"]
        receipt = read(folder / "generated.json")
        if receipt["voice_sha256"] != case["voice_sha256"]:
            raise ValueError(f"Source audio checksum mismatch: {case['id']}")
        with np.load(folder / "smplx.npz", allow_pickle=False) as motion:
            joints, rotation, _, errors = retarget(motion)
        root_xyz = np.tile([0.0, 0.0, .789], (len(joints), 1))
        sample = folder / "sample-000.npz"
        np.savez_compressed(sample, qpos=np.column_stack((root_xyz, rotation, joints)), fps=30)
        write(folder / "receipt.json", dict(status="ok", frames=len(joints), **receipt,
              **errors, retarget_seconds=time.monotonic()-started, qpos_sha256=digest(sample)))
        print(case["id"], len(joints), "retargeted", flush=True)


def rollout(model, decoder, rest, listener_folder, playing, count, native_tail=None):
    from head_display.listening_control import ListeningControl
    from head_display.proprioception import state
    from sonic import G1Simulation

    sim = G1Simulation(model, decoder)
    for _ in range(WARMUP_TICKS):
        sim.step(rest)
    first = np.r_[sim.data.qpos, sim.data.qvel, sim.last, np.concatenate(
        [window.ravel() for window in sim.history])]
    initial = hashlib.sha256(first.tobytes()).hexdigest()
    listener = ListeningControl(listener_folder)
    poses = [sim.data.qpos.copy()]
    refs = []
    for tick in range(count + (TAIL_TICKS if native_tail is None else len(native_tail))):
        rotation = sim.orientation()
        if tick < count:
            ref = listener.apply(playing(tick, rotation), True)
        elif native_tail is not None:
            ref = native_tail[tick - count]
        else:
            current = sim.data
            body = state(current.qpos[7:], current.qvel[6:], current.qpos[3:7], current.qvel[3:6])
            ref = listener.apply(rest, False, body)
        sim.step(ref, rotation)
        poses.append(sim.data.qpos.copy())
        refs.append(ref.copy())
    return np.asarray(poses), np.asarray(refs), initial


def physical_metrics(model, poses, active):
    import mujoco
    from scipy.spatial.transform import Rotation

    model_points = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
                    "left_ankle_roll_link", "right_ankle_roll_link")
    nodes = [model.body(name).id for name in model_points]
    data = mujoco.MjData(model)
    xyz = []
    relative = []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        p = data.xpos[nodes].copy()
        xyz.append(p)
        relative.append((p[1:3] - p[0]) @ data.xmat[nodes[0]].reshape(3, 3))
    xyz = np.asarray(xyz)
    speed = np.linalg.norm(np.diff(relative, axis=0), axis=-1)
    speed *= FPS
    n = len(active)
    quiet = ~active
    settled_pause = quiet.copy()
    for index in np.flatnonzero(np.diff(np.r_[False, quiet].astype(int)) == 1):
        settled_pause[index:index+20] = False
    turn = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
    tilt = np.degrees(np.arccos(np.clip(turn[:, 2, 2], -1, 1)))
    step = np.degrees(np.abs(np.diff(poses[:, 7:], axis=0)))
    jerk = np.linalg.norm(np.diff(relative, n=3, axis=0), axis=-1) * FPS**3
    p95 = lambda values: float(np.percentile(values, 95)) if values.size else None
    feet = xyz[:, 3:, :2] - xyz[0, 3:, :2]
    return dict(
        voiced_wrist_torso_mean_m_s=float(speed[:n][active].mean()) if active.any() else None,
        quiet_wrist_torso_p95_m_s=p95(speed[:n][quiet]),
        settled_pause_wrist_torso_p95_m_s=p95(speed[:n][settled_pause]),
        tail_wrist_torso_p95_m_s=p95(speed[n:]),
        settled_tail_wrist_torso_p95_m_s=p95(speed[n+25:]),
        voiced_wrist_jerk_p95_m_s3=p95(jerk[:n-2][active[2:]]),
        max_joint_step_deg=float(step.max()),
        min_pelvis_m=float(poses[:, 2].min()),
        max_pelvis_tilt_deg=float(tilt.max()),
        max_foot_displacement_m=float(np.linalg.norm(feet, axis=-1).max()),
        fell=bool(np.any((poses[:, 2] < .56) | (tilt > 45))),
        voiced_ticks=int(active.sum()), pause_ticks=int(quiet.sum()),
        settled_pause_ticks=int(settled_pause.sum()),
    )


def measure_holdout(args):
    import mujoco
    from head_display.block_runtime import BlockPolicy
    from head_display.listening_control import standing_reference
    from sonic import ASSETS, session

    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    decoder = session("model_decoder")
    rest = standing_reference(args.listener)
    controllers = {"archived": BlockPolicy(args.original), "pilot": BlockPolicy(args.pilot)}
    results = []
    with np.load(args.source, allow_pickle=False) as source:
        ends, select, ids = source["ends"], ~source["train"], source["ids"]
        starts = np.r_[0, ends[:-1]]
        features = source["features"]
        if int(select.sum()) != 10:
            raise ValueError("Expected all ten original held-out clips")
        for i in np.flatnonzero(select):
            original = features[starts[i]:ends[i]].astype("f4")
            quiet = (original[:, 392] < .5) & (original[:, 384] < .02)
            edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
            ranges = [(a, b) for a, b in zip(edges[::2], edges[1::2])
                      if b-a >= 6 and a >= 15 and b+15 <= len(quiet)]
            if not ranges:
                raise ValueError(f"Missing an eligible held-out pause in {ids[i]}")
            a, b = max(ranges, key=lambda pair: pair[1] - pair[0])
            # Include voiced context on both sides and end on an actual voiced source row.
            stop = b + 30 if b + 30 < len(original) else len(original)
            stop = b + 1 + int(np.flatnonzero(~quiet[b:stop])[-1])
            window = original[max(0, a - 35):stop]
            voiced = np.repeat((window[:, 392] >= .5) | (window[:, 384] >= .02), 4)
            row = dict(id=str(ids[i]), pause_start_coarse=int(a), pause_stop_coarse=int(b), models={})
            for label, policy in controllers.items():
                state = policy.start(np.random.default_rng(SEED + int(i)))
                native = np.concatenate([state.predict(window[j:j+4]) for j in range(0, len(window), 4)])
                tail = state.settle(blocks=7, ending=True)[:TAIL_TICKS]
                poses, _, initial = rollout(model, decoder, rest, args.listener,
                    lambda tick, _: native[tick], len(native), native_tail=tail)
                row["models"][label] = physical_metrics(model, poses, voiced)
                if row.setdefault("initial_sha256", initial) != initial:
                    raise ValueError("Controller warmups differed")
            results.append(row)
            print(row["id"], "held-out physics measured", flush=True)
    write(args.output, dict(cases=results, corpus_sha256=digest(args.source),
        provenance="Unchanged held-out speaker IDs, free-running native predictions, identical true feature rows",
        tail="Each checkpoint supplies its own terminal BlockState.settle prediction to the native controller."))


def measure(args):
    import mujoco
    from head_display.listening_control import listening_bundle, standing_reference
    from head_display.speech_activity import samples_mask
    from sonic import ASSETS, session

    manifest = read(args.manifest)
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    encoder, decoder = session("model_encoder"), session("model_decoder")
    rest = standing_reference(args.listener)
    checksums = {name: digest(ASSETS / name) for name in ("model_encoder.onnx", "model_decoder.onnx")}
    models = args.models.split(",")
    listener = listening_bundle(args.listener)
    listener_hashes = {path.name: digest(path) for path in sorted(listener.glob("listening-*")) if path.is_file()}
    rows = []
    if args.traces:
        args.traces.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="matched-cospeech-", dir=args.scratch) as temp:
        work = Path(temp)
        if "diffusion" in models:
            from speech_features import Meaning
            policy = diffusion_policy(args.graphs, args.scales, work)
            meaning = Meaning(threads=1)
            checksums.update({name: digest(args.graphs / name) for name in ARCHIVED_GRAPHS})
            checksums["fullbody-diffusion.pt"] = digest(args.checkpoint)
            checksums["block-scales.npz"] = digest(args.scales)
        for case in manifest["cases"]:
            wav = args.source / case["source"] / "voice.wav"
            if digest(wav) != case["voice_sha256"]:
                raise ValueError(f"Source audio checksum mismatch: {case['id']}")
            pcm, rate = sf.read(wav, dtype="int16")
            active = samples_mask(pcm, rate)
            ticks = len(active)
            row = dict(id=case["id"], source=case["source"], duration_s=len(pcm)/rate,
                       voice_sha256=case["voice_sha256"], models={})
            for name in models:
                start = time.monotonic()
                input_digest = None
                feature_report = {}
                if name == "standing":
                    reference = lambda tick, measured: rest
                elif name == "diffusion":
                    if args.pcm_feature_gate:
                        feature_report = dict(quiet_feature_rows=0, quiet_feature_rows_changed=0)
                    native = diffusion_references(policy, meaning, pcm, rate, case["phrases"], ticks,
                                                  case["kimodo"]["seed"], work,
                                                  pcm_activity=active if args.pcm_feature_gate else None,
                                                  feature_report=feature_report)
                    reference = lambda tick, measured: native[tick]
                else:
                    motion_root = getattr(args,name)
                    sample = motion_root / case["kimodo"]["id"] / "sample-000.npz"
                    receipt = sample.with_name("receipt.json")
                    if not sample.is_file() or not receipt.is_file():
                        row["models"][name] = dict(status="waiting_for_worker")
                        continue
                    input_digest = digest(sample)
                    provenance = read(receipt)
                    if provenance["status"] != "ok":
                        raise ValueError(f"Source motion generation failed for {case['id']}")
                    expected_digest = (provenance["samples"][0]["sha256"] if name == "kimodo"
                                       else provenance["qpos_sha256"])
                    if input_digest != expected_digest:
                        raise ValueError(f"Source motion does not match the {name} receipt for {case['id']}")
                    if name != "kimodo" and provenance["voice_sha256"] != case["voice_sha256"]:
                        raise ValueError(f"{name} used different PCM for {case['id']}")
                    stance, _, _ = rollout(model, decoder, rest, args.listener,
                                           lambda tick, measured: rest, 0)
                    reference = pose_reference(sample, len(pcm)/rate, ticks, stance[0], encoder)
                generated = time.monotonic()
                poses, refs, initial = rollout(model, decoder, rest, args.listener, reference, ticks)
                old = row.setdefault("matched_initial_state_sha256", initial)
                if initial != old:
                    raise ValueError("Compared controllers did not start from identical physical state")
                result = physical_metrics(model, poses, active)
                row["models"][name] = dict(status="measured", **result, proposal_seconds=generated-start,
                                           rollout_seconds=time.monotonic()-generated,
                                           source_motion_sha256=input_digest,
                                           **feature_report,
                                           reference_sha256=hashlib.sha256(refs.astype("<f4").tobytes()).hexdigest())
                if args.traces:
                    np.savez_compressed(args.traces / f"{case['id']}-{name}.npz",
                                        fps=FPS, time=np.arange(len(refs))/FPS, poses=poses,
                                        voiced=active, audio_duration_s=len(pcm)/rate)
            rows.append(row)
            print(case["id"], {name: item["status"] for name, item in row["models"].items()}, flush=True)
    write(args.output, dict(fps=FPS, tail_s=TAIL_TICKS/FPS, weights_sha256=checksums,
                           source_manifest_sha256=digest(args.manifest), listener_sha256=listener_hashes,
                           models=models, notes={
                               "standing": "Same official native SONIC standing reference throughout.",
                               "diffusion": args.diffusion_label,
                               "kimodo": "Text and phrase durations only. Stock G1 qpos with heading alignment and 0.2 s entrance blend through the official encoder and decoder.",
                               "semtalk": "Released audio-conditioned model and existing whole-body retargeting. The same orientation-aware SONIC tracking and 0.2 s entrance blend as Kimodo.",
                               "echo": "Released ECHO-G voice and text model in native G1 joint and attitude coordinates.",
                               "gesturelsm": "Released GestureLSM predictions retargeted through the SMPL-X G1 converter.",
                               "quiet": "Within the reply, raw controller proposals are unchanged. After it, all use the same selected listening controller.",
                               "naturalness": "Physical proxies only. The reported wrist, jerk, and foot values do not measure human preference.",
                           }, cases=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("freeze")
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("restore-scales")
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("generate-semtalk")
    for name in ("source", "manifest", "output"):
        command.add_argument("--" + name, type=Path, required=True)
    command = sub.add_parser("retarget-semtalk")
    for name in ("manifest", "output"):
        command.add_argument("--" + name, type=Path, required=True)
    command = sub.add_parser("measure-holdout")
    for name in ("source", "original", "pilot", "listener", "output"):
        command.add_argument("--" + name, type=Path, required=True)
    command = sub.add_parser("measure")
    for name in ("source", "manifest", "output", "listener"):
        command.add_argument("--" + name, type=Path, required=True)
    for name in ("checkpoint", "graphs", "scales", "kimodo", "semtalk", "echo", "gesturelsm", "scratch", "traces"):
        command.add_argument("--" + name, type=Path)
    command.add_argument("--models", default="standing,diffusion,kimodo")
    command.add_argument("--pcm-feature-gate", action="store_true")
    command.add_argument("--diffusion-label", default=(
        "Exact archived full-body ONNX exports, restored checkpoint scales, and original BlockPolicy.phrase on retained phrase PCM."))
    args = parser.parse_args()
    if args.mode == "measure":
        if set(args.models.split(",")) - {"standing", "diffusion", "kimodo", "semtalk", "echo", "gesturelsm"}:
            parser.error("Unknown comparison controller")
        if "diffusion" in args.models and None in (args.checkpoint, args.graphs, args.scales):
            parser.error("Diffusion requires --checkpoint, --graphs and --scales")
        for name in ("kimodo","semtalk","echo","gesturelsm"):
            if name in args.models.split(",") and getattr(args,name) is None:
                parser.error(f"{name} requires --{name}")
        measure(args)
    elif args.mode == "freeze":
        freeze(args)
    elif args.mode == "restore-scales":
        restore_scales(args.checkpoint, args.output)
    elif args.mode == "generate-semtalk":
        generate_semtalk(args)
    elif args.mode == "measure-holdout":
        measure_holdout(args)
    else:
        retarget_semtalk(args)
