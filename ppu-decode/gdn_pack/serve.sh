#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  baseline) worker=vllm.v1.worker.gpu_worker.Worker ;;
  pack) worker=gdn_pack.worker.GdnPackWorker ;;
  *) echo 'Usage: bash serve.sh baseline|pack' >&2; exit 2 ;;
esac

: "${MODEL:?Set MODEL to the local Qwen3.8-27B checkpoint directory}"
: "${CUDA_VISIBLE_DEVICES:?Select a single idle PPU}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || exit 2

root=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$root/..${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_AOT_COMPILE=0
export VLLM_CACHE_ROOT="$root/.local/cache/fa/$1"

if [[ -n "${GDN_BENCH_TAG:-}" ]]; then
  export PYTHONPATH="$root/../round2:$root/../../ppu-profiler:$PYTHONPATH"
  export PPU_PROFILE_DIR="$root/.local/$GDN_BENCH_TAG"
  worker=replay_worker.CheckWorker
  if [[ "$1" == pack ]]; then worker=gdn_pack.bench_worker.PackCheckWorker; fi
fi

exec vllm serve "$MODEL" --worker-cls "$worker" \
  --host 127.0.0.1 --port "${PORT:-18603}" --served-model-name window-demo \
  --max-num-seqs 1 --max-model-len 2048 --dtype bfloat16 \
  --gpu-memory-utilization 0.80 --no-enable-prefix-caching \
  --language-model-only --attention-backend FLASH_ATTN
