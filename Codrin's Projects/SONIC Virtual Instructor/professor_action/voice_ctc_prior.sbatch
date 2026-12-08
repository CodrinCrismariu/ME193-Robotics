#!/bin/bash
#SBATCH --job-name=prof-voice-ctc
#SBATCH --partition=gpu
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|l40s|h100|h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.log
set -euo pipefail
umask 077
run="$SLURM_SUBMIT_DIR"
cd "$1"
ground="$PWD/experiments/grounded-motion-v1"
whisper="$ground/runs/digital-question-whisper"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
export PYTHONPATH="$run/python:$whisper/runtime:$PWD"
base="$ground/runs/shoulder-mirror-fresh-speech/models/piper-professor-070-clock"
refresh="$PWD/data/professor-action/voice_refresh"
earlier="$PWD/experiments/voice-polish-v1"
models="$run/playback/models"
mkdir -p "$models"
ln -sfn "$base" "$models/baseline"
piper-env/bin/python -u -m professor_action.voice_ctc_prior --bundle "$base" \
    --checkpoint checkpoints/piper-articulation/epoch-035/weights.ckpt \
    --original-receipt checkpoints/piper-articulation/training.json --previous-train "$earlier/data/train.jsonl" \
    --manifest "$refresh/train.jsonl" --wavs data/professor-action/teacher --reader assets/voice-asr \
    --whisper "$whisper/models/sherpa-onnx-whisper-tiny.en" --out "$models/ctc" \
    --exclude "$earlier/data/evaluation.jsonl" "$refresh/evaluation.jsonl" \
    data/professor-action/voice-test.jsonl data/professor-action/voice-test-round2.jsonl \
    data/professor-action/voice-transfer-test.jsonl
if [[ ! -f "$models/ctc/acoustic.onnx" ]]; then
    echo 'The pronunciation fit did not pass independent development scoring.'
    exit 0
fi
for split in polish refresh transfer; do
    if [[ "$split" == polish ]]; then
        lines="$earlier/data/evaluation.jsonl"
        teacher="$earlier/teacher"
    elif [[ "$split" == refresh ]]; then
        lines="$refresh/evaluation.jsonl"
        teacher="$refresh/teacher"
    else
        lines="$PWD/data/professor-action/voice-transfer-test.jsonl"
        teacher="$PWD/data/professor-action/teacher-transfer-test"
    fi
    count=$(wc -l < "$lines")
    for label in baseline ctc; do
        piper-env/bin/python -u -c 'import onnxruntime as ort,runpy;ort.set_seed(3084);runpy.run_module("professor_action.board_vits",run_name="__main__")' \
            --home "$run/playback" --bundle "$label" --lines "$lines" --out "$run/$split/$label" --limit "$count"
    done
    piper-env/bin/python -u -m professor_action.compare_voice_whisper \
        --model "$whisper/models/sherpa-onnx-whisper-tiny.en" --lines "$lines" \
        --take "Baseline=$run/$split/baseline" --take "CTC=$run/$split/ctc" --out "$run/$split/whisper.json"
    voice-env/bin/python -u -m professor_action.score_voice --lines "$lines" --ref assets/voice/private/held-out.wav \
        --reader assets/voice-asr --speaker "$refresh/assets/voice/evaluation/wavlm" --matched-teacher "$teacher" \
        --take "Baseline=$run/$split/baseline" --take "CTC=$run/$split/ctc" \
        --out "$run/$split/evaluation" --device cuda
done
