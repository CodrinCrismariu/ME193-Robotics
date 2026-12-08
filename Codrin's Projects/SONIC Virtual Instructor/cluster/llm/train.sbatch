#!/bin/bash
#SBATCH --job-name=prof-llm-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --nice=10000
#SBATCH --output=logs/llm-train-%j.out
# LoRA fine-tune, merge, convert to GGUF and quantize for the Uno Q.
# Usage: sbatch cluster/llm/train.sbatch <run-name> [extra train_lora args]
set -eu
NAME=${1:?run name}; shift
BASE=/cluster/tufts/c26fa1me0193/ccrism01
source $BASE/llm-env/llm.sh
export HF_HUB_OFFLINE=1
OUT=checkpoints/llm/$NAME
nvidia-smi -L
python -u cluster/llm/train_lora.py --data data/llm --out "$OUT" "$@"
PYTHONPATH=$BASE/llama.cpp/gguf-py python -u $BASE/llama.cpp/convert_hf_to_gguf.py "$OUT/merged" --outtype f16 --outfile "$OUT/model-f16.gguf"
for q in Q4_0 Q4_K_M Q8_0; do
  $BASE/llama.cpp/build/bin/llama-quantize "$OUT/model-f16.gguf" "$OUT/model-$q.gguf" $q > /dev/null
done
ls -la "$OUT"/*.gguf
