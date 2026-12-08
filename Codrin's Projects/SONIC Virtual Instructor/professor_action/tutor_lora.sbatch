#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tutor-lora-%j.log

set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python=../../kimodo-env/bin/python
sha256sum -c source.sha256
"$python" -B - <<'PY'
import json
from pathlib import Path
from professor_action.kimodo_tutor_bench import FROZEN_SHA
gate=json.loads(Path('candidate_miss.json').read_text())
if gate['cases_sha256'] != FROZEN_SHA or gate['native_pass'] or gate['source'] != 'Uno LFM2.5 ordered candidate':
    raise SystemExit('An observed Uno routing miss is required before this contingency runs')
PY
out="results/$SLURM_JOB_ID"
mkdir -p "$out"
version=${FIXTURE_VERSION:-1}
if [[ "$version" == 2 ]]; then
    steps=96
    "$python" -Bu -m professor_action.tutor_lora score --base base --dev --out "$out/base-dev.json"
else
    steps=64
fi
"$python" -Bu -m professor_action.tutor_lora train --base base --fixture train.jsonl --fixture-version "$version" --steps "$steps" --out "$out/adapter"
if [[ "$version" == 2 ]]; then
    "$python" -Bu -m professor_action.tutor_lora score --base base --adapter "$out/adapter" --dev --out "$out/adapter-dev.json"
else
    "$python" -Bu -m professor_action.tutor_lora score --base base --cases eval/kimodo_tutor_cases.json --out "$out/base-eval.json"
fi
"$python" -Bu -m professor_action.tutor_lora score --base base --adapter "$out/adapter" --cases eval/kimodo_tutor_cases.json --out "$out/adapter-eval.json"
