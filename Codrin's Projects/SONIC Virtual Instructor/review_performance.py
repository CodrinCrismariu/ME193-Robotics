"""Regenerate the fixed, same-narration SONIC comparison and test speech conditioning."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from demo import run
from engine import MotionSimulator
from motion_quality import measure
from semtalk_motion import prepare_conditions
from sonic import ROOT, FPS, body_metrics, rollout

BASE = ROOT / "runs" / "phrasing-review"
CASES = ("feedback", "imu", "attention", "bow-speaking", "still-speaking", "drift")


def source(name):
    folder = BASE / "previous" / name
    row = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    return folder, row, {k:row[k] for k in ("prompt", "reply", "motion")}


def pauses(robot, qpos, words):
    wrists = body_metrics(robot, qpos)["local"][:, 4:6]
    speed = np.linalg.norm(np.gradient(gaussian_filter1d(wrists, 2, axis=0), axis=0), axis=2) * FPS
    t = np.arange(len(speed)) / FPS
    voice = np.zeros(len(t), bool)
    gap = np.zeros_like(voice)
    for word in words:
        voice |= (t >= word["start"]) & (t < word["end"])
    for a, b in zip(words, words[1:]):
        if b["start"] - a["end"] >= .35:
            gap |= (t >= a["end"]) & (t < b["start"])
    def rate(mask):
        return round(float(np.mean(speed[mask]) * 100), 2) if mask.any() else None
    return dict(internal_pause_seconds=round(gap.sum() / FPS, 2), mean_wrist_cm_s_during_words=rate(voice),
                mean_wrist_cm_s_in_pauses=rate(gap))


def normalized_distance(pred, ref):
    groups = {"spine":[3,6,9], "neck_head":[12,15], "hips_knees_ankles":[1,2,4,5,7,8],
              "shoulders_elbows_wrists":list(range(16,22)), "fingers":list(range(25,55))}
    def angles(joints):
        a = Rotation.from_rotvec(pred["poses"][:, joints].reshape(-1, 3))
        b = Rotation.from_rotvec(ref["poses"][:, joints].reshape(-1, 3))
        return round(float(np.rad2deg(np.sqrt(np.mean((a.inv() * b).magnitude() ** 2)))), 3)
    return {key:angles(joints) for key, joints in groups.items()}


def controls(model):
    jobs = []
    for name in ("feedback", "imu"):
        d, row, _ = source(name)
        jobs.append((row["reply"], d / "voice.wav"))
    a, b = prepare_conditions(jobs)
    with np.load(a) as data:
        original = dict(data)
    with np.load(b) as data:
        other = dict(data)
    body, _ = model.decode_condition(jobs[0][0], a)
    repeat, _ = model.decode_condition(jobs[0][0], a)
    report = {"same_input_max_abs_pose_error_rad":float(abs(body["poses"] - repeat["poses"]).max())}
    for variant in ("other_transcript", "sound_shifted_one_second"):
        changed = dict(original)
        if variant == "other_transcript":
            for field in ("tokens", "clip"):
                idx = np.rint(np.linspace(0, len(other[field])-1, len(original[field]))).astype(int)
                changed[field] = other[field][idx]
        else:
            for field in ("hubert", "rhythm"):
                changed[field] = np.roll(original[field], 30, axis=0)
        with TemporaryDirectory() as temp:
            altered = Path(temp) / "condition.npz"
            np.savez(altered, **changed)
            result, _ = model.decode_condition(jobs[0][0], altered)
        report[variant + "_rms_local_joint_difference_deg"] = normalized_distance(result, body)
    return report


def evaluate():
    actor = MotionSimulator()
    results = {}
    for name in CASES:
        old, row, plan = source(name)
        dest = BASE / "matched" / name
        _, res = run(actor, plan["prompt"], row["seed"], dest, video=False, plan=plan, prepared_voice=old/"voice.wav")
        wav = (dest / "voice.wav").read_bytes()
        if wav != (old / "voice.wav").read_bytes():
            raise AssertionError("Narration differs for " + name)
        with np.load(old / "trajectory.npz") as prev, np.load(dest / "trajectory.npz") as new:
            previous, revised = prev["qpos"], new["qpos"]
            if not np.isfinite(revised).all() or revised[:, 2].min() < .5:
                raise AssertionError("Simulation lost balance in " + name)
            words = res["metrics"].get("word_spans", [])
            case = {"original_wav_sha256":hashlib.sha256(wav).hexdigest(), "speech_seconds":res["metrics"]["speech_seconds"],
                    "before":measure(actor.robot, previous), "after":measure(actor.robot, revised)}
            if words:
                case.update(before_pause_timing=pauses(actor.robot, previous, words), after_pause_timing=pauses(actor.robot, revised, words))
            if name == "feedback":
                lead = new["warmup_tokens"]
                replay = rollout(np.vstack((lead, new["sonic_tokens"])), actor.robot, actor.decoder)[len(lead):]
                case["max_abs_qpos_difference_from_native_sonic_replay"] = float(abs(replay - revised).max())
                if case["max_abs_qpos_difference_from_native_sonic_replay"] > 1e-6:
                    raise AssertionError("The saved SONIC tokens do not reproduce the trajectory.")
            results[name] = case
        print(name, case["after"]["min_pelvis_m"], flush=True)
    report = dict(cases=results, controls=controls(actor.performance))
    (BASE / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def make_video():
    from compare_motion import paired_segment
    from render import render_video
    name = "feedback"
    old, _, plan = source(name)
    dest = BASE / "matched" / name
    with np.load(dest / "trajectory.npz") as new:
        video = render_video(plan, new["qpos"], dest, dest / "voice.wav", detail=new.get("avatar_detail"))
    result = dest / "result.json"
    result.write_text(json.dumps({**json.loads(result.read_text()), **video}, indent=2), encoding="utf-8")
    paired_segment(old, dest, ("PREVIOUS G1", "REVISED G1"), BASE / "same-audio-comparison.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-only", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if not args.video_only:
        evaluate()
    if not args.metrics_only:
        make_video()

