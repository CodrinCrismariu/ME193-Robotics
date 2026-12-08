#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --dependency=singleton
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=logs/diffusion-plan-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
voice-env/bin/python -u -m professor_action.plan_net --data data/professor-action/diffusion-plans --out checkpoints/diffusion-plan --device cuda --weights-only

