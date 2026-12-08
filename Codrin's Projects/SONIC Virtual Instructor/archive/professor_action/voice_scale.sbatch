#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=46G
#SBATCH --time=04:00:00
#SBATCH --output=logs/voice-scale-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
voice-env/bin/python -u -m professor_action.teacher_voice --lines data/professor-action/voice-test.jsonl --out data/professor-action/teacher-test --device cuda --batch 6 --limit 30
voice-env/bin/python -u -m professor_action.scale_text --target 2700 --batch 12
voice-env/bin/python -u -m professor_action.teacher_voice --device cuda --batch 8 --limit 2700
voice-env/bin/python -u -m professor_action.audit_voice --reader assets/voice-asr --device cuda

