#!/bin/bash
#SBATCH --job-name=film-qwen
#SBATCH --partition=preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100-32G|rtx_6000-24G|a100-80G|a100-40G|l40s-48G|h100-80G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --nice=10000
#SBATCH --output=logs/film-qwen-%j.out
# Film narration takes with Qwen3-TTS 1.7B Base, cloned from the private professor reference.
# Usage (from $B/sonic-virtual-instructor): sbatch cluster/film-qwen.sbatch
set -eu
umask 077
B=/cluster/tufts/c26fa1me0193/ccrism01
W=$B/film-qwen
export UV_CACHE_DIR=$B/.uv-cache HF_HOME=$B/hf-cache
if [ ! -x $B/qwen-tts-env/bin/python ]; then
  ~/.local/bin/uv venv $B/qwen-tts-env --python 3.12
  VIRTUAL_ENV=$B/qwen-tts-env ~/.local/bin/uv pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  VIRTUAL_ENV=$B/qwen-tts-env ~/.local/bin/uv pip install qwen-tts==0.1.1 soundfile
fi
source $B/qwen-tts-env/bin/activate
MODEL=$B/hf-models/Qwen3-TTS-12Hz-1.7B-Base
[ -f $MODEL/model.safetensors ] || python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir='$MODEL')"
nvidia-smi -L
python -u films/explainer/qwen_takes.py --model $MODEL --ref $W/ref --lines $W/lines.jsonl --out $W/takes
