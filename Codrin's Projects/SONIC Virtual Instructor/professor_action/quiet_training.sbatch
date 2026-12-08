#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/prof-quiet-train-%j.log
set -euo pipefail
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
../../piper-env/bin/python -u -m professor_action.quiet_training --folder checkpoints/listening-stop-v1
