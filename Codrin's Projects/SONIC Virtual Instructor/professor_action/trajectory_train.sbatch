#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/trajectory-train-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/kinematics-env/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
dataset="${TRAJECTORY_DATA:-data/trajectory-v1}"
destination="${TRAJECTORY_OUT:-checkpoints/trajectory-v1}"
test -f "$dataset/manifest.json"
../../piper-env/bin/python -u -m professor_action.trajectory_train \
  --data "$dataset" --out "$destination" --steps 2400 --device cuda "$@"
