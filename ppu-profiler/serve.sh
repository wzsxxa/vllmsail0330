#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Set MODEL to the checkpoint directory}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PPU_PROFILE_DIR="$PWD/.local"
mkdir -p "$PPU_PROFILE_DIR"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
exec vllm serve "$MODEL" --host 127.0.0.1 --port "${PORT:-18527}" \
  --worker-cls window_worker.WindowWorker --served-model-name window-demo \
  --max-num-seqs 1 --max-model-len 2048 --dtype bfloat16 \
  --gpu-memory-utilization 0.80 --no-enable-prefix-caching --language-model-only "$@"
