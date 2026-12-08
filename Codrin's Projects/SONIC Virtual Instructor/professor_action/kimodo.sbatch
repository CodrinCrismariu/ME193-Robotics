#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=52G
#SBATCH --time=02:00:00
#SBATCH --output=logs/kimodo-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/assets/hf-kimodo"
export HUGGINGFACE_CACHE_DIR="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export LOCAL_CACHE=true
export TEXT_ENCODER_MODE=local
export OMP_NUM_THREADS=4
kimodo-env/bin/python -u -m professor_action.kimodo_teacher --samples 4 --steps 40

