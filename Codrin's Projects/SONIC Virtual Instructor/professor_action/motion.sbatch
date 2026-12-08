#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=01:40:00
#SBATCH --output=logs/action-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
voice-env/bin/python -u -m professor_action.train_motion --data data/professor-action/beat50 --actions data/professor-action/actions --out checkpoints/action-pilot --device cuda --steps 2400 --complete

