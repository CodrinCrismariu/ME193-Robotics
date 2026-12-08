#!/bin/bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
trial=data/professor-action/voice_refresh
teacher="$trial/teacher"
evaluation="$trial/evaluation"
lines="$trial/evaluation.jsonl"
voice-env/bin/python -u -m professor_action.score_voice --lines "$lines" --ref assets/voice/private/held-out.wav --reader assets/voice-asr --speaker "$trial/assets/voice/evaluation/wavlm" --matched-teacher "$teacher" --teacher "$teacher" --take "Piper70=$trial/piper70" --take "Refresh=$trial/refresh" --out "$evaluation" --device "${1:-cpu}"
PYTHONPATH="$trial/pydeps" voice-env/bin/python -m professor_action.compare_timbre --lines "$lines" --teacher "$teacher" --take "Piper70=$trial/piper70" --take "Refresh=$trial/refresh" --out "$evaluation/prosody.json"
piper-env/bin/python -m professor_action.voice_refresh_summary
