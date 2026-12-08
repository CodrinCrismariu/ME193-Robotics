#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/professor-articulation-%j.log
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
export PATH="$PWD/piper-env/bin:$PATH"
batch=$(python -c 'import torch; m=torch.cuda.get_device_properties(0).total_memory/2**30;print(24 if m>=65 else (16 if m>=33 else 8))')
precision=$(python -c 'import torch;print("bf16-mixed" if torch.cuda.is_bf16_supported() else "32-true")')
python -u -m professor_action.piper_student train --base assets/teachers/piper-hifi92 --start checkpoints/piper-speaker/epoch-035/weights.ckpt --manifest data/professor-action/accepted.jsonl --wavs data/professor-action/teacher --out checkpoints/piper-articulation --cache data/professor-action/piper-cache --calibration data/professor-action/voice-test.jsonl --epochs 35 --lines 2688 --segment 16384 --batch "$batch" --lr .00006 --precision "$precision"
python -m professor_action.piper_student export --checkpoint checkpoints/piper-articulation/epoch-035/weights.ckpt --out checkpoints/piper-articulation/professor.onnx

