#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=logs/reach-runtime-%j.log
set -euo pipefail
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
cd "$SLURM_SUBMIT_DIR"
../../voice-env/bin/python -u -m professor_action.train_reach_runtime \
    --beat data/action-head-fullbody --source ../../data/professor-action \
    --baseline checkpoints/reach-curve --v2 checkpoints/reach-curve-v2 \
    --out checkpoints/reach-curve-v3
