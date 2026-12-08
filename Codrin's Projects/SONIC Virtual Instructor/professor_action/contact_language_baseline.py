"""Run the frozen zero-shot LFM parser on the learned parser's independent test."""
from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path

from head_display.spatial_language import PROMPT_SHA256, SCHEMA_SHA256, parse_spatial_goals
from professor_action.contact_protocol import NEW
from professor_action.spatial_language_eval import hash_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for label, (prompt, expected) in NEW.items():
        row = parse_spatial_goals(args.url, prompt, timeout=120)
        rows[label] = dict(prompt=prompt, expected=expected, **asdict(row))
        print(label, row.goals, row.error, flush=True)
    report = dict(model_sha256=hash_file(args.model), prompt_sha256=PROMPT_SHA256,
                  schema_sha256=SCHEMA_SHA256, slurm_job_id=os.environ.get("SLURM_JOB_ID"), rows=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
