"""Select a palm-feedback gain on sampled capture poses and validate on separate tracks."""
import argparse
import json
from pathlib import Path

import numpy as np

from head_display.spatial_reach import SpatialReach
from professor_action.novel_eval import Landmarks
from professor_action.reach_benchmark import simulate
from professor_action.reach_transfer import TransferMetric
from sonic import REST, session
from sonic_reference import ReferenceStream


def capture_targets(args, body):
    groups = json.loads((args.bundle / "source-split.json").read_text())["train"]
    rng = np.random.default_rng(args.seed)
    selected = []
    for kind in ("BEAT2", "Kimodo"):
        available = [s for s in groups if s.startswith(kind + "/")]
        selected.append(rng.choice(available, size=args.count, replace=False))
    tracks = np.stack(selected, axis=1).ravel()
    palms = [body.names["left_palm"], body.names["right_palm"]]
    chest = body.names["torso"]
    neutral = body.forward(REST)[0]
    for index, track in enumerate(tracks):
        kind, name = track.split("/")
        path = args.beat / (name + ".npz") if kind == "BEAT2" else args.source / "kimodo" / (name + ".npz")
        with np.load(path, allow_pickle=False) as data:
            joints = data["joints"] if kind == "BEAT2" else data["qpos"][:, 7:]
        # Draw the target from an active part of the recorded motion. No prompt,
        # test relation, or manually supplied end pose enters this selection.
        frames = np.unique(np.linspace(0, len(joints) - 1, 24, dtype=int))
        xyz = np.array([body.forward(joints[i])[0] for i in frames])
        relative = xyz[:, palms] - xyz[:, chest, None]
        travel = np.linalg.norm(relative - (neutral[palms] - neutral[chest]), axis=-1)
        frame = np.argsort(travel.max(axis=1))[len(travel) * 3 // 4]
        hands = [travel[frame].argmax()] if index % 3 else [0, 1]
        contacts = [dict(hand=("left", "right")[h], anchor="torso", offset=relative[frame, h].tolist()) for h in hands]
        yield dict(track=str(track), frame=int(frames[frame]), subset="fit" if index < args.count else "validation",
                   goals=dict(mode="reach", intent="contact", contacts=contacts))


def assess(pose, profile, times, goals, metric):
    if not profile["selected"]:
        return None
    end = profile["actual_start_s"] + profile["approach_s"] + 1.
    positions = metric.points(pose[1:][(times >= end - .5) & (times < end)])
    errors = []
    for contact in goals["contacts"]:
        hand = metric.names[contact["hand"] + "_palm"]
        target = metric.names[contact["anchor"]]
        errors.append(np.linalg.norm(positions[:, hand] - positions[:, target] - contact["offset"], axis=1))
    return dict(palm_error_m=float(np.max(errors, axis=0).mean()), min_pelvis_m=float(pose[:, 2].min()),
                max_step_deg=float(np.rad2deg(np.abs(np.diff(pose[:, 7:], axis=0)).max())))


def main(args):
    model = SpatialReach(args.bundle)
    landmarks = Landmarks()
    metric = TransferMetric(landmarks.m, args.bundle)
    enc, dec = session("model_encoder"), session("model_decoder")
    quiet = ReferenceStream(np.tile(REST, (2, 1)), np.eye(3), enc).token(0, np.eye(3))
    times = np.arange(-60, 340) / 50
    reference = np.r_[0., 0., .789, 1., 0., 0., 0., REST]
    base = times, np.repeat(quiet[None], len(times), axis=0), np.stack([reference, reference])
    rows = []
    for example in capture_targets(args, model.body):
        trials = {}
        for gain in (0., 1., 2.):
            model.contact_gain = gain
            poses, profile, _ = simulate(landmarks, enc, dec, base, example["goals"], model, 0.)
            trials[str(gain)] = assess(poses, profile, times, example["goals"], metric)
        rows.append(dict(**example, trials=trials))
    summary = {}
    for subset in ("fit", "validation"):
        valid = [r for r in rows if r["subset"] == subset and all(r["trials"].values())]
        if len(valid) < 3:
            raise ValueError("Too few realizable validation targets")
        summary[subset] = {}
        for gain in ("0.0", "1.0", "2.0"):
            values = [r["trials"][gain] for r in valid]
            summary[subset][gain] = dict(targets=len(valid),
                mean_palm_error_m=float(np.mean([v["palm_error_m"] for v in values])),
                lowest_pelvis_m=min(v["min_pelvis_m"] for v in values),
                worst_joint_step_deg=max(v["max_step_deg"] for v in values))
    def eligible(row, baseline):
        return row["lowest_pelvis_m"] >= .5 and row["worst_joint_step_deg"] <= 1.10 * baseline["worst_joint_step_deg"]
    fit, valid = summary["fit"], summary["validation"]
    choices = [g for g in fit if eligible(fit[g], fit["0.0"])]
    best = min(choices, key=lambda g: fit[g]["mean_palm_error_m"]) if choices else "0.0"
    selected = best if eligible(valid[best], valid["0.0"]) and valid[best]["mean_palm_error_m"] < valid["0.0"]["mean_palm_error_m"] else "0.0"
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(selected_gain=float(selected), fitted_gain=float(best), summary=summary, tracks=rows,
                  metric="Mean worst-palm error over the final 0.5 s of each hold, in body coordinates")
    (args.out / "tracking.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "tracks"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "out", "beat", "source"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=9372)
    main(parser.parse_args())
