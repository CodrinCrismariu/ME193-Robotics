#!/bin/bash
set -eu
cd "$HOME/sonic-instructor"
trial=checks/action-head
if [ ! -s "$trial/results/vibes-encoder.json" ]; then
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -u "$trial/board_codec.py" encode > "$trial/results/vibes-encoder.log" 2>&1
fi
bin/llama-b12847/llama-server -m "$trial/models/vibes-deploy-q4.gguf" --host 127.0.0.1 --port 8119 -t 4 -tb 4 -c 1536 -np 1 -b 96 --no-webui --poll 0 --poll-batch 0 >"$trial/results/vibes-server.log" 2>&1 &
model_pid=$!
trap 'kill "$model_pid" 2>/dev/null || true' EXIT
for i in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8119/health >/dev/null 2>&1; then break; fi
    sleep 1
done
.venv/bin/python -u "$trial/board_trials.py" vibes > "$trial/results/vibes.log" 2>&1
awk '$1=="VmHWM:" {print $2}' "/proc/$model_pid/status" >"$trial/results/vibes-server-peak-kib.txt"
kill "$model_pid"
wait "$model_pid" || true
trap - EXIT
OPENBLAS_NUM_THREADS=1 "$trial/codecenv/bin/python" -u "$trial/board_codec.py" decode >"$trial/results/vibes-decoder.log" 2>&1

