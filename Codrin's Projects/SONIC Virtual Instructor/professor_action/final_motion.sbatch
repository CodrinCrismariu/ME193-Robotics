#!/bin/bash
#SBATCH --job-name=prof-motion-final
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=01:30:00
#SBATCH --output=logs/action-final-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
voice-env/bin/python -u -m professor_action.train_motion --device cuda --data data/professor-action/beat50 --actions data/professor-action/kimodo-validated --extra data/professor-action/kimodo-speech --prompt-bank data/professor-action/speech-instructions.npz --out checkpoints/action-final --clock --complete --steps 6200 --codec-steps 700 --fit-rows 60000 --kmeans 24

