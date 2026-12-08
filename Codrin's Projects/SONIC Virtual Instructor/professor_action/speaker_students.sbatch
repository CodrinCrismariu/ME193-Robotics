#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=42G
#SBATCH --time=04:00:00
#SBATCH --output=logs/professor-timbre-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 USE_TF=0 USE_FLAX=0
voice-env/bin/python -u -m professor_action.teacher_voice --lines data/professor-action/voice-test-round2.jsonl --out data/professor-action/teacher-test-round2 --limit 30 --device cuda --batch 6
for size in 2 7; do
    voice-env/bin/python -u -m professor_action.speaker_distill --base "assets/voice/private/pocket-cache/pocket-${size}m" --start "checkpoints/pocket-${size}m-distilled/model.safetensors" --out "checkpoints/pocket-${size}m-timbre" --wavs data/professor-action/teacher --manifest data/professor-action/accepted.jsonl --lines 4000 --steps 1500 --batch 4 --perceptual 2.8 --device cuda --threads 4
done

