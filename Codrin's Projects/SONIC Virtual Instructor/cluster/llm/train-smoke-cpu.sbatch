#!/bin/bash
#SBATCH --job-name=prof-llm-smoke
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --nice=10000
#SBATCH --output=logs/llm-smoke-%j.out
# CPU smoke test of LoRA training + merge + GGUF conversion + quantization on fake rows.
set -eu
BASE=/cluster/tufts/c26fa1me0193/ccrism01
source $BASE/llm-env/llm.sh
export HF_HUB_OFFLINE=1
OUT=checkpoints/llm/smoke-cpu
python -u cluster/llm/train_lora.py --data data/llm-fake --out "$OUT" --epochs 0.4 --batch 4 --rank 8
PYTHONPATH=$BASE/llama.cpp/gguf-py python -u $BASE/llama.cpp/convert_hf_to_gguf.py "$OUT/merged" --outtype f16 --outfile "$OUT/model-f16.gguf"
$BASE/llama.cpp/build/bin/llama-quantize "$OUT/model-f16.gguf" "$OUT/model-Q4_0.gguf" Q4_0 > /dev/null
ls -la "$OUT"/*.gguf
echo SMOKE-OK
