"""Run the frozen spatial language parser against held-out instructions and controls."""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import platform
import statistics

from head_display.spatial_language import PROMPT_SHA256, SCHEMA_SHA256, parse_spatial_goals

LABELS = tuple(f"{name}-{index}" for name in ("behind", "knee", "crown", "shoulder") for index in (1, 2))
CONTROLS = {
    "bow-definition": ("Explain what a bow is.", "speech"),
    "bow-negative": ("Tell me what a bow is without demonstrating it.", "speech"),
    "explain-control": ("Explain what an encoder measures.", "speech"),
    "hand-placement-negative": ("Tell me what it means to cover your ears. Do not move your hands.", "speech"),
    "bow-command": ("Bow while explaining feedback control.", "legacy"),
    "sequence-command": ("Offer a left-handed high five, then step back.", "legacy"),
}


FRESH = {
    "palms-posterior": ("Meet your palms just to the rear of your belt line.", "contact"),
    "contralateral-knee": ("Put the palm of your left hand against the front of your right kneecap.", "contact"),
    "upper-head": ("Rest one palm on each side of the very top of your skull.", "contact"),
    "contralateral-shoulder": ("Bring the left palm across the front of your body until it meets the right shoulder.", "contact"),
    "own-elbow": ("Place the right palm against the outside of the left elbow.", "contact"),
    "both-lateral-hips": ("With one palm on each side, put your hands against the outside of your hips.", "contact"),
    "verbal-only": ("Talk through what it means when someone touches their knee. Keep your hands where they are.", "speech"),
    "plain-lesson": ("In a sentence, why do gearboxes change torque?", "speech"),
    "turn-command": ("Turn slowly to your right and take one small step.", "legacy"),
    "wave-command": ("Use your right hand to wave hello.", "legacy"),
}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    prompts = json.loads(args.prompts.read_text(encoding="utf-8-sig"))
    cases = [(label, prompts[label], "contact", "original_retest", "") for label in LABELS]
    cases += [(label, *pair, "original_control_retest", "") for label, pair in CONTROLS.items()]
    cases += [(label, *pair, "fresh", "") for label, pair in FRESH.items()]
    if args.cue_voice:
        saved_voice = json.loads(args.cue_voice.read_text(encoding="utf-8-sig"))
        cases.append(("recorded-spoken-cue", prompts["crown-1"], "contact", "recorded_cue_trial", saved_voice["spoken_text"]))
    model_digest = hash_file(args.model)
    rows = {}
    for label, prompt, expected, group, utterance in cases:
        parsed = parse_spatial_goals(args.url, prompt, utterance=utterance, timeout=120)
        result = dict(prompt=prompt, group=group, expected_intent=expected,
                      matches_expected=(parsed.goals or {}).get("intent") == expected, **asdict(parsed))
        if utterance:
            result.update(utterance=utterance, voice_sha256=saved_voice["output_sha256"])
        rows[label] = result
        print(json.dumps(dict(label=label, goals=parsed.goals, error=parsed.error,
                              seconds=round(parsed.elapsed_seconds, 3), usage=parsed.usage,
                              timings=parsed.timings)), flush=True)
    latency = [row["elapsed_seconds"] for row in rows.values()]
    report = dict(model=args.model.name, model_sha256=model_digest, llama_server=args.server_version,
                  prompt_sha256=PROMPT_SHA256, schema_sha256=SCHEMA_SHA256,
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=platform.node(),
                  threads=os.environ.get("SLURM_CPUS_PER_TASK"),
                  original_retest_labels=list(LABELS), control_labels=list(CONTROLS), fresh_labels=list(FRESH),
                  valid_results=sum(row["goals"] is not None for row in rows.values()),
                  reach_routes=sum((rows[label]["goals"] or {}).get("mode") == "reach" for label in LABELS),
                  matched_controls=sum(rows[label]["matches_expected"] for label in CONTROLS),
                  matched_fresh_intents=sum(rows[label]["matches_expected"] for label in FRESH),
                  latency_seconds=dict(median=statistics.median(latency), maximum=max(latency)), rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--server-version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cue-voice", type=Path)
    run(parser.parse_args())
