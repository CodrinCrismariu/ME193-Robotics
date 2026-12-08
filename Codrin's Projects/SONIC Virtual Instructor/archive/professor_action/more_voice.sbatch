#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=46G
#SBATCH --time=04:00:00
#SBATCH --output=logs/professor-voice-expansion-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
voice-env/bin/python -u -m professor_action.scale_text --target 5300 --batch 12 --voice-style
voice-env/bin/python -u -m professor_action.teacher_voice --device cuda --batch 8 --limit 5300
voice-env/bin/python -u -m professor_action.audit_voice --reader assets/voice-asr --device cuda

