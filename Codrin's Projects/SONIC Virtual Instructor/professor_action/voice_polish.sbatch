#!/bin/bash
#SBATCH --job-name=prof-voice-polish
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|l40s|h100|h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.log
set -euo pipefail
umask 077
run="$SLURM_SUBMIT_DIR"
cd "$1"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
piper="$PWD/piper-env/bin/python"
voice="$PWD/voice-env/bin/python"
baseline="$PWD/checkpoints/piper-articulation"
refresh="$PWD/data/professor-action/voice_refresh"
data="$run/data"
out="$run/candidate"
rig="$run/playback"
if [[ ! -s "$data/selection.json" ]]; then
    "$piper" "$run/voice_polish_prepare.py" "$data"
fi
read -r batch precision < <("$piper" -c 'import torch; m=torch.cuda.get_device_properties(0).total_memory/2**30; print(12 if m>=45 else 8, "bf16-mixed" if torch.cuda.is_bf16_supported() else "32-true")')
if [[ ! -r "$out/epoch-004/weights.ckpt" ]]; then
    "$piper" -u -m professor_action.piper_student train \
        --base assets/teachers/piper-hifi92 --start "$baseline/epoch-035/weights.ckpt" \
        --manifest "$data/train.jsonl" --wavs data/professor-action/teacher \
        --out "$out" --cache data/professor-action/piper-cache --calibration "$data/calibration.jsonl" \
        --epochs 4 --lines "$(wc -l < "$data/train.jsonl")" --segment 24576 --batch "$batch" \
        --lr .00002 --precision "$precision"
fi
mkdir -p "$rig/models"
ln -sfn "$refresh/playback/models/piper70" "$rig/models/piper70"
cp -n "$out/professor.onnx.json" "$out/epoch-004/professor.onnx.json"
"$piper" -m professor_action.piper_student export \
    --checkpoint "$out/epoch-004/weights.ckpt" --out "$out/epoch-004/professor.onnx"
"$piper" -m professor_action.split_vits "$out/epoch-004"
ln -sfn "$out/epoch-004" "$rig/models/polish"
lines="$data/evaluation.jsonl"
n=$(wc -l < "$lines")
for label in piper70 polish; do
    "$piper" -m professor_action.board_vits --home "$rig" --bundle "$label" --lines "$lines" --out "$run/$label" --limit "$n"
done
"$voice" -u -m professor_action.teacher_voice --lines "$lines" --out "$run/teacher" --limit "$n" --device cuda --batch 1
for label in piper70 polish teacher; do
    test "$(find "$run/$label" -maxdepth 1 -name '*.wav' | wc -l)" -eq "$n"
done
"$voice" -u -m professor_action.score_voice --lines "$lines" --ref assets/voice/private/held-out.wav \
    --reader assets/voice-asr --speaker "$refresh/assets/voice/evaluation/wavlm" --matched-teacher "$run/teacher" \
    --teacher "$run/teacher" --take "Piper70=$run/piper70" --take "Polish=$run/polish" --out "$run/evaluation" --device cuda
PYTHONPATH="$refresh/pydeps" "$voice" -m professor_action.compare_timbre --lines "$lines" --teacher "$run/teacher" \
    --take "Piper70=$run/piper70" --take "Polish=$run/polish" --out "$run/evaluation/prosody.json"
