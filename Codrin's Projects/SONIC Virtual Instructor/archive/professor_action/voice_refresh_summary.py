"""Summarize paired evaluation and timing on the trial machine."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("data/professor-action/voice_refresh")


def read(path):
    return json.loads((ROOT / path).read_text())


def paired(base, candidate, metric, reduce):
    deltas = np.asarray([candidate[row["id"]][metric] - row[metric] for row in base])
    draws = np.random.default_rng(20261130).choice(deltas, size=(3000, len(deltas)))
    return dict(delta=float(reduce(deltas)),
                bootstrap_95=np.quantile(reduce(draws, axis=1), [0.025, 0.975]).tolist())


def summarize():
    scores = read("evaluation/scores.json")
    prosody = read("evaluation/prosody.json")["models"]
    summary = dict(scores={}, timing={}, paired_changes={})
    for name in ("Piper70", "Refresh", "Qwen"):
        summary["scores"][name] = {key: value for key, value in scores[name].items() if key != "lines"}
    for name, folder in (("Piper70", "piper70"), ("Refresh", "refresh")):
        timings = read(folder + "/timings.json")
        summary["timing"][name] = dict(
            first_audible_pcm_s=float(np.median([row["first_audible_pcm_s"] for row in timings])),
            synthesis_wall_s=float(np.median([row["synth_wall_s"] for row in timings])),
            real_time_factor=float(np.median([row["synth_wall_s"]/row["seconds"] for row in timings])),
            checkpoint_sha256=timings[0]["checkpoint_sha256"])
        summary["scores"][name]["prosody"] = prosody[name]["metrics"]
    for source, keys in ((scores, ("wer", "cosine", "paired_teacher_cosine")),
                         (prosody, ("pitch_semitone_error", "pitch_range_error_st",
                                    "spectral_shape_error_db", "duration_relative_error"))):
        other = {row["id"]: row for row in source["Refresh"]["lines"]}
        for key in keys:
            summary["paired_changes"][key] = paired(
                source["Piper70"]["lines"], other, key, np.mean if key == "wer" else np.median)
    (ROOT / "evaluation/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    summarize()
