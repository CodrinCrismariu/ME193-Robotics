#!/bin/bash
# Create the LLM fine-tuning environment in the course project space (never in $HOME: quota).
# Usage (login node): bash cluster/llm/setup_env.sh
set -euo pipefail
BASE=/cluster/tufts/c26fa1me0193/ccrism01
ENV=$BASE/llm-env
export UV_CACHE_DIR=$BASE/.cache/uv
export HF_HOME=$BASE/.cache/huggingface
export PIP_CACHE_DIR=$BASE/.cache/pip
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"
if [ ! -x "$ENV/bin/python" ]; then
  uv venv --python 3.12 "$ENV"
fi
source "$ENV/bin/activate"
# vLLM brings a matching CUDA PyTorch; install it first, then the training stack.
uv pip install "vllm==0.11.0"
uv pip install "transformers>=4.57,<5" "peft>=0.17" "accelerate>=1.10" "datasets>=4.0" sentencepiece protobuf gguf numpy
cat > "$ENV/llm.sh" <<EOF
export UV_CACHE_DIR=$UV_CACHE_DIR
export HF_HOME=$HF_HOME
export PIP_CACHE_DIR=$PIP_CACHE_DIR
export TRITON_CACHE_DIR=$BASE/.cache/triton
export VLLM_CACHE_ROOT=$BASE/.cache/vllm
source $ENV/bin/activate
EOF
python -c "import torch, transformers, peft, vllm; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'vllm', vllm.__version__)"
