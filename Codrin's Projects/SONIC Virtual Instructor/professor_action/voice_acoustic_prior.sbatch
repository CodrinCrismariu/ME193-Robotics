#!/bin/bash
#SBATCH --job-name=prof-voice-prior
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|l40s|h100|h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:18:00
#SBATCH --output=%x-%j.log
set -euo pipefail
umask 077
run="$SLURM_SUBMIT_DIR"
cd "$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 PYTHONPATH="$PWD"
base="$PWD/experiments/grounded-motion-v1/runs/shoulder-mirror-fresh-speech/models/piper-professor-070-clock"
refresh="$PWD/data/professor-action/voice_refresh"
earlier="$PWD/experiments/voice-polish-v1"
models="$run/playback/models"
mkdir -p "$models"
ln -sfn "$base" "$models/baseline"
piper-env/bin/python -u "$run/voice_acoustic_prior.py" --bundle "$base" \
    --checkpoint checkpoints/piper-articulation/epoch-035/weights.ckpt \
    --original-receipt checkpoints/piper-articulation/training.json --previous-train "$earlier/data/train.jsonl" \
    --manifest "$refresh/train.jsonl" --wavs data/professor-action/teacher --cache data/professor-action/piper-cache \
    --out "$models/acoustic" --exclude "$earlier/data/evaluation.jsonl" "$refresh/evaluation.jsonl" \
    data/professor-action/voice-test.jsonl data/professor-action/voice-test-round2.jsonl \
    data/professor-action/voice-transfer-test.jsonl
if [[ ! -f "$models/acoustic/acoustic.onnx" ]]; then
    echo 'The constrained fit did not improve validation loss.'
    exit 0
fi
for split in polish refresh; do
    if [[ "$split" == polish ]]; then
        lines="$earlier/data/evaluation.jsonl"
        teacher="$earlier/teacher"
    else
        lines="$refresh/evaluation.jsonl"
        teacher="$refresh/teacher"
    fi
    count=$(wc -l < "$lines")
    for label in baseline acoustic; do
        piper-env/bin/python -u -c 'import onnxruntime as ort,runpy;ort.set_seed(3084);runpy.run_module("professor_action.board_vits",run_name="__main__")' \
            --home "$run/playback" --bundle "$label" --lines "$lines" --out "$run/$split/$label" --limit "$count"
    done
    voice-env/bin/python -u -m professor_action.score_voice --lines "$lines" --ref assets/voice/private/held-out.wav \
        --reader assets/voice-asr --speaker "$refresh/assets/voice/evaluation/wavlm" --matched-teacher "$teacher" \
        --take "Baseline=$run/$split/baseline" --take "Constrained=$run/$split/acoustic" \
        --out "$run/$split/evaluation" --device cuda
done
