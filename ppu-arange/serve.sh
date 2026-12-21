#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  base) worker=window_worker.WindowWorker ;;
  cached) worker=cache_worker.CachedWorker ;;
  *) echo 'Usage: bash serve.sh base|cached'; exit 2 ;;
esac
export PPU_PROFILE_DIR="$PWD/.local/$1"
mkdir -p "$PPU_PROFILE_DIR"
export PYTHONPATH="$PWD:$PWD/../ppu-profiler${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
echo $$ > "$PPU_PROFILE_DIR/pid"
exec vllm serve "${MODEL:?Set MODEL to the local Qwen3.8-27B path}" \
 --host 127.0.0.1 --port "${PORT:-18528}" --worker-cls "$worker" \
 --served-model-name window-demo --max-num-seqs 1 --max-model-len 2048 \
 --dtype bfloat16 --gpu-memory-utilization 0.80 --no-enable-prefix-caching --language-model-only
