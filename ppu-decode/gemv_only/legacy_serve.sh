#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  baseline) worker=window_worker.WindowWorker ;;
  gemv) worker=legacy_worker.GemvWorker ;;
  *) echo 'Usage: bash legacy_serve.sh baseline|gemv' >&2; exit 2 ;;
esac
: "${MODEL:?Set MODEL}" "${CUDA_VISIBLE_DEVICES:?Select one idle card}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || exit 2
export PYTHONPATH="$PWD:$PWD/../round3:$PWD/../../ppu-profiler${PYTHONPATH:+:$PYTHONPATH}"
export PPU_PROFILE_DIR="$PWD/.local/${GEMV_TAG:-$1}"
mkdir -p "$PPU_PROFILE_DIR"
export VLLM_USE_AOT_COMPILE=0 VLLM_CACHE_ROOT="$PWD/.local/cache/$1"

exec vllm serve "$MODEL" --worker-cls "$worker" \
  --host 127.0.0.1 --port "${PORT:-18603}" --served-model-name window-demo \
  --max-num-seqs 1 --max-model-len 2048 --dtype bfloat16 \
  --gpu-memory-utilization 0.80 --no-enable-prefix-caching \
  --language-model-only --attention-backend FLASH_ATTN
