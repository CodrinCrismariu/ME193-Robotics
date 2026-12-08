#!/bin/bash
#SBATCH --job-name=prof-llm-data
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --nice=10000
#SBATCH --output=logs/llm-data-%j.out
# Teacher model writes the professor fine-tuning set. Usage: sbatch cluster/llm/dataset.sbatch [extra make_dataset args]
set -eu
source /cluster/tufts/c26fa1me0193/ccrism01/llm-env/llm.sh
export HF_HUB_OFFLINE=1
nvidia-smi -L
python -u cluster/llm/make_dataset.py --teacher Qwen/Qwen3-32B-FP8 --out data/llm "$@"
