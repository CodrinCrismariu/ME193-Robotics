#!/bin/bash
#SBATCH --job-name=instructor-stream
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --nice=10000
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
course_env="${COURSE_TORCH_ENV:-/cluster/tufts/c26fa1me0193/$USER/mujoco-env}"
module load "$(cat "$course_env/python_module")"
source "$course_env/bin/activate"
export PYTHONUNBUFFERED=1
dataset="${INSTRUCTOR_COSPEECH_DATA:-data/cospeech.npz}"
if [ ! -f "$dataset" ] && [ -f ../data/cospeech.npz ]; then dataset=../data/cospeech.npz; fi
python -m training.train_block_motion --dataset "$dataset" --output checkpoints/block-motion.pt

