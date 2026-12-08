#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pocket-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
for size in 2 7;do
    voice-env/bin/python -u -m professor_action.train_voice --base "assets/voice/private/pocket-cache/pocket-${size}m" --out "checkpoints/pocket-${size}m-distilled" --lines 2000 --steps 2800 --batch 6 --lr .000012 --device cuda --threads 4
done

