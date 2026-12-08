#!/bin/bash
#SBATCH --job-name=prof-llm-eval
#SBATCH --partition=preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80G|a100-40G|l40-48G|l40s-48G|h100-80G|h200-141G|rtx_a6000-48G|rtx_6000_ada-48G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --nice=10000
#SBATCH --output=logs/llm-eval-%j.out
# Usage: sbatch cluster/llm/eval.sbatch <model> [<model> ...]
set -eu
BASE=/cluster/tufts/c26fa1me0193/ccrism01
source $BASE/llm-env/llm.sh
export HF_HUB_OFFLINE=1
python -u cluster/llm/eval_replies.py --out logs/llm-eval-$SLURM_JOB_ID.json --models "$@"
