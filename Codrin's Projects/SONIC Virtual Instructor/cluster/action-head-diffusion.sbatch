#!/bin/bash
#SBATCH --job-name=instructor-diff
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --nice=10000
#SBATCH --output=logs/diff-%j.out
set -eu
base=/cluster/tufts/c26fa1me0193/ccrism01/mujoco-env
module load "$(cat "$base/python_module")"
source "$base/bin/activate"
python -u -m action_head.train --data data/training.npz --output checkpoints/native-action-head.pt
python - <<'PY'
import numpy as np
with np.load('data/training.npz') as z, np.load('data/joints.npz') as j:
    np.savez('data/diffusion.npz', features=z['features'], target=np.column_stack((z['target'],j['joints'])), train=z['train'], ends=z['ends'])
PY
python -u train_block_motion.py --dataset data/diffusion.npz --output checkpoints/fullbody-diffusion.pt --steps 8000 --batch 128

