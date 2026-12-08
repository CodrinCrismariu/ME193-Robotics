#!/bin/bash
#SBATCH --job-name=instructor-head
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --nice=10000
#SBATCH --output=logs/head-%j.out
set -eu
base=/cluster/tufts/c26fa1me0193/ccrism01/mujoco-env
module load "$(cat "$base/python_module")"
source "$base/bin/activate"
python -u -m action_head.train --data data/training.npz --output checkpoints/native-action-head.pt

