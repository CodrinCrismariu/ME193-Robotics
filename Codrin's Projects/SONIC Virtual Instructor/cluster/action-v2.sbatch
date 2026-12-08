#!/bin/bash
#SBATCH --job-name=action-v2
#SBATCH --partition=preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100-32G|rtx_6000-24G|a100-80G|a100-40G|l40s-48G|h100-80G
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --nice=10000
#SBATCH --output=logs/action-v2-%j.out
# Train text-conditioned action diffusion v2. Usage: sbatch cluster/action-v2.sbatch [--steps N --out DIR ...]
set -eu
umask 077
B=/cluster/tufts/c26fa1me0193/ccrism01
source $B/kimodo-env/bin/activate
nvidia-smi -L
python -u -m training.train_action_v2 "$@"
