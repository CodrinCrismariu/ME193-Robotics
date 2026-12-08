#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/professor-voice-refresh-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
export PATH="$PWD/piper-env/bin:$PATH"
trial=data/professor-action/voice_refresh
out=checkpoints/piper-refresh
eval_lines="$trial/evaluation.jsonl"
calibration=data/professor-action/voice-test.jsonl
baseline=checkpoints/piper-articulation
test_home="$trial/playback"
teacher="$trial/teacher"
reader=assets/voice-asr
speaker="$trial/assets/voice/evaluation/wavlm"
[[ -r "$speaker/pytorch_model.bin" && -r assets/voice/private/held-out.wav ]]
read -r batch precision < <(python -c 'import torch; m=torch.cuda.get_device_properties(0).total_memory/2**30; print(24 if m>=65 else (16 if m>=33 else 8), "bf16-mixed" if torch.cuda.is_bf16_supported() else "32-true")')
head -n 8 "$calibration" > "$trial/calibration.jsonl"
lines=$(wc -l < "$trial/train.jsonl")
python -u -m professor_action.piper_student train --base assets/teachers/piper-hifi92 --start "$baseline/epoch-035/weights.ckpt" --manifest "$trial/train.jsonl" --wavs data/professor-action/teacher --out "$out" --cache data/professor-action/piper-cache --calibration "$trial/calibration.jsonl" --epochs 8 --lines "$lines" --segment 16384 --batch "$batch" --lr .00003 --precision "$precision"
python -m professor_action.piper_student export --checkpoint "$out/epoch-008/weights.ckpt" --out "$out/professor.onnx"
mkdir -p "$test_home/models/piper70"
cp "$baseline"/professor.onnx{,.json} "$test_home/models/piper70/"
ln -sfn "$PWD/$out" "$test_home/models/refresh"
python -m professor_action.split_vits "$test_home/models/piper70"
python -m professor_action.split_vits "$out"
for voice in piper70 refresh; do
  python -m professor_action.board_vits --home "$test_home" --bundle "$voice" --lines "$eval_lines" --out "$trial/$voice"
done
voice-env/bin/python -u -m professor_action.teacher_voice --lines "$eval_lines" --out "$teacher" --limit 24 --device cuda --batch 1
test "$(find "$teacher" -maxdepth 1 -name '*.wav' | wc -l)" -eq "$(wc -l < "$eval_lines")"
bash professor_action/voice_refresh_evaluate.sh cuda
