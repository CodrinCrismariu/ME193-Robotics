"""Validate tracking from independently sampled, physically moving BEAT2 starting states."""
import argparse
import json
from pathlib import Path

import numpy as np

from head_display.spatial_reach import SpatialReach
from professor_action.novel_eval import Landmarks
from professor_action.reach_benchmark import simulate
from professor_action.reach_transfer import TransferMetric
from professor_action.tracking_calibration import assess, capture_targets
from sonic import REST, session
from sonic_reference import ReferenceStream


def main(args):
    model = SpatialReach(args.bundle)
    if model.contact_gain <= 0:
        raise ValueError("Use the gain selected on separate static capture targets")
    landmarks = Landmarks()
    metric = TransferMetric(landmarks.m, args.bundle)
    enc, dec = session("model_encoder"), session("model_decoder")
    quiet = ReferenceStream(np.tile(REST, (2, 1)), np.eye(3), enc).token(0, np.eye(3))
    time = np.arange(-160, 340) / 50
    q0 = np.r_[0., 0., .789, 1., 0., 0., 0., REST]
    targets = list(capture_targets(args, model.body))
    previous = json.loads((args.bundle / "tracking.json").read_text())
    used = {r["track"] for r in targets + previous["tracks"]}
    sources = json.loads((args.bundle / "source-split.json").read_text())["train"]
    available = [s for s in sources if s.startswith("BEAT2/") and s not in used]
    rng = np.random.default_rng(args.seed + 1)
    starts = rng.choice(available, size=len(targets), replace=False)
    rows = []
    for target, track in zip(targets, starts):
        with np.load(args.source / "beat50" / (track.split("/")[1]+".npz")) as data:
            native = data["fsq"].reshape(-1, 64).astype("f4") / 16.
        take = len(time) - 60
        offset = int(rng.integers(len(native) - take + 1))
        nominal = np.concatenate([np.repeat(quiet[None],60,axis=0), native[offset:offset+take]])
        trials = {}
        for track_approach in (False, True):
            model.track_approach = track_approach
            poses, profile, _ = simulate(landmarks, enc, dec, (time, nominal, np.stack([q0,q0])),
                                         target["goals"], model, 0.)
            trials["approach_and_hold" if track_approach else "hold_only"] = assess(poses, profile, time, target["goals"], metric)
        rows.append(dict(**target, initial_motion=str(track), source_start=offset, trials=trials))
    summary = {}
    for split in ("fit", "validation"):
        valid = [r for r in rows if r["subset"] == split and all(r["trials"].values())]
        if len(valid) < 3:
            raise ValueError("Too few completed paired rollouts")
        summary[split] = {}
        for mode in ("hold_only", "approach_and_hold"):
            values = [r["trials"][mode] for r in valid]
            summary[split][mode] = dict(n=len(values), mean_error_m=np.mean([r["palm_error_m"] for r in values]),
                worst_step_deg=max(r["max_step_deg"] for r in values), min_height_m=min(r["min_pelvis_m"] for r in values))
    def improved(row):
        baseline, candidate = row["hold_only"], row["approach_and_hold"]
        return (candidate["min_height_m"] >= .5 and candidate["worst_step_deg"] <= 1.1*baseline["worst_step_deg"]
                and candidate["mean_error_m"] < baseline["mean_error_m"])
    selection = all(improved(split) for split in summary.values())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"tracking.json").write_text(json.dumps(dict(selected_gain=model.contact_gain,
        track_approach=selection, summary=summary, tracks=rows),indent=2))
    print(json.dumps(dict(track_approach=selection, summary=summary),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle","out","source","beat"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,default=81547)
    p.add_argument("--count",type=int,default=8)
    main(p.parse_args())
