#!/bin/bash
#SBATCH --job-name=kimodo-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --nice=10000
#SBATCH --output=logs/kimodo-v2-%j.out
# Kimodo teacher takes for live text-to-motion v2. Resumable: finished takes are skipped.
set -eu
umask 077
B=/cluster/tufts/c26fa1me0193/ccrism01
export HF_HOME=$B/.cache/huggingface HF_HUB_OFFLINE=1
source $B/kimodo-env/bin/activate
nvidia-smi -L
python -u -m professor_action.kimodo_teacher --rows ${ROWS:-data/professor-action/kimodo-v2-rows.jsonl} \
  --out ${OUTDIR:-data/professor-action/kimodo-v2} --samples ${SAMPLES:-8} --steps 40
