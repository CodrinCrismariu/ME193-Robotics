#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/prof-brake-train-%j.log
set -euo pipefail
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/kinematics-env/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
../../piper-env/bin/python -u -m professor_action.quiet_brake_training \
    --out checkpoints/listening-stop-v2 --reference checkpoints/listening-stop-v1 \
    --geometry checkpoints/reach-curve/robot-geometry.npz
