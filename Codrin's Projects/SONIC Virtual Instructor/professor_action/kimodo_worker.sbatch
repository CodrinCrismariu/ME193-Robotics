#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=52G
#SBATCH --time=01:00:00
#SBATCH --output=logs/kimodo-worker-%j.log
#SBATCH --signal=B:TERM@60
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/assets/hf-kimodo"
export HUGGINGFACE_CACHE_DIR="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 LOCAL_CACHE=true TEXT_ENCODER_MODE=local
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec kimodo-env/bin/python -u -m professor_action.kimodo_worker --spool runs/kimodo-worker-v1
