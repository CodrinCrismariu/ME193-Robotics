#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/professor-piper-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
export PATH="$PWD/piper-env/bin:$PATH"
voice-env/bin/python -u -m professor_action.teacher_voice --lines data/professor-action/voice-transfer-test.jsonl --out data/professor-action/teacher-transfer-test --limit 8 --device cuda --batch 4
batch=$(python -c 'import torch; m=torch.cuda.get_device_properties(0).total_memory/2**30; print(24 if m>=36 else (16 if m>=18 else 8))')
precision=$(python -c 'import torch; print("bf16-mixed" if torch.cuda.is_bf16_supported() else "32-true")')
python -u -m professor_action.piper_student train --base assets/teachers/piper-hifi92 --manifest data/professor-action/accepted.jsonl --wavs data/professor-action/teacher --out checkpoints/piper-speaker --cache data/professor-action/piper-cache --calibration data/professor-action/voice-test.jsonl --epochs 35 --lines 1920 --batch "$batch" --precision "$precision" --workers 2
python -m professor_action.piper_student export --checkpoint checkpoints/piper-speaker/epoch-035/weights.ckpt --out checkpoints/piper-speaker/professor.onnx

