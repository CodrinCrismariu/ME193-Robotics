#!/bin/bash
#SBATCH --job-name=prof-voice-rhythm
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|l40s|h100|h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:32:00
#SBATCH --output=%x-%j.log
set -euo pipefail
umask 077
run="$SLURM_SUBMIT_DIR"
cd "$1"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 PYTHONPATH="$PWD"
piper="$PWD/piper-env/bin/python"
voice="$PWD/voice-env/bin/python"
earlier="$PWD/experiments/voice-polish-v1"
refresh="$PWD/data/professor-action/voice_refresh"
base="$PWD/experiments/grounded-motion-v1/runs/shoulder-mirror-fresh-speech/models/piper-professor-070-clock"
rig="$run/playback"
candidate="$rig/models/rhythm"
mkdir -p "$rig/models"
ln -sfn "$base" "$rig/models/baseline"
if [[ ! -r "$candidate/training.json" ]]; then
    "$piper" -u "$run/voice_rhythm.py" --checkpoint checkpoints/piper-articulation/epoch-035/weights.ckpt \
        --config "$base/professor.onnx.json" --manifest "$earlier/data/train.jsonl" \
        --wavs data/professor-action/teacher --cache data/professor-action/piper-cache --out "$candidate"
fi
"$piper" -m professor_action.piper_student export --checkpoint "$candidate/weights.ckpt" --out "$candidate/professor.onnx"
"$piper" -m professor_action.split_vits "$candidate"
lines="$earlier/data/evaluation.jsonl"
count=$(wc -l < "$lines")
for label in baseline rhythm; do
    "$piper" -u -m professor_action.board_vits --home "$rig" --bundle "$label" --lines "$lines" --out "$run/$label" --limit "$count"
    [[ "$(find "$run/$label" -maxdepth 1 -name '*.wav' | wc -l)" -eq "$count" ]]
done
"$voice" -u -m professor_action.score_voice --lines "$lines" --ref assets/voice/private/held-out.wav \
    --reader assets/voice-asr --speaker "$refresh/assets/voice/evaluation/wavlm" --matched-teacher "$earlier/teacher" \
    --take "Baseline=$run/baseline" --take "Rhythm=$run/rhythm" --out "$run/evaluation" --device cuda
PYTHONPATH="$refresh/pydeps:$PWD" "$voice" -m professor_action.compare_timbre --lines "$lines" --limit "$count" \
    --teacher "$earlier/teacher" --take "Baseline=$run/baseline" --take "Rhythm=$run/rhythm" --out "$run/evaluation/prosody.json"
