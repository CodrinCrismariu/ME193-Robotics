#!/bin/bash
# Build llama.cpp at the same release the Uno Q runs (b12847) for GGUF conversion and quantization.
# Usage (login node): bash cluster/llm/build_llamacpp.sh
set -euo pipefail
BASE=/cluster/tufts/c26fa1me0193/ccrism01
SRC=$BASE/llama.cpp
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch b12847 https://github.com/ggml-org/llama.cpp "$SRC"
fi
cd "$SRC"
cmake -B build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build --target llama-quantize llama-cli llama-server -j 8 > /dev/null
ls -la build/bin/llama-quantize
