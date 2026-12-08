#!/bin/bash
#SBATCH --job-name=g1-instructor
#SBATCH --dependency=singleton
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
course_env="${COURSE_TORCH_ENV:-/cluster/tufts/c26fa1me0193/$USER/mujoco-env}"
module load "$(cat "$course_env/python_module")"
source "$course_env/bin/activate"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
case "$1" in
    pretrain|sft) python train_language.py "$@" ;;
    motion) shift; python train_motion.py "$@" ;;
    speech) shift; python train_cospeech.py "$@" ;;
    *) echo "Expected pretrain, sft, motion or speech" >&2; exit 2 ;;
esac
