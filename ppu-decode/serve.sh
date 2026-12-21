#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TEST_OP="${1%%-*}"
extra=()
if [[ "$TEST_OP" == fresh ]]; then
  export VLLM_CACHE_ROOT="$PWD/.local/$1/cache"
  export VLLM_USE_AOT_COMPILE=0
  TEST_OP=base
fi
if [[ "$TEST_OP" == triton ]]; then
  extra=(--attention-backend TRITON_ATTN)
  TEST_OP=base
fi
if [[ "$TEST_OP" == fa ]]; then
  extra=(--attention-config '{"flash_attn_max_num_splits_for_cuda_graph":1}')
  TEST_OP=base
fi
if [[ "$TEST_OP" != base ]]; then
  export VLLM_CACHE_ROOT="${OP_CACHE:-$PWD/.local/$1/cache}"
  export VLLM_USE_AOT_COMPILE=0
fi
worker=ops_worker.OpsWorker
if [[ "$TEST_OP" == base ]]; then worker=window_worker.WindowWorker; fi
export PPU_PROFILE_DIR="$PWD/.local/$1"
mkdir -p "$PPU_PROFILE_DIR"
export PYTHONPATH="$PWD:$PWD/../ppu-profiler${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
echo $$ > "$PPU_PROFILE_DIR/pid"
exec vllm serve "${MODEL:?Set MODEL to the local Qwen3.8-27B path}" \
 --host 127.0.0.1 --port "${PORT:-18528}" --worker-cls "$worker" \
 --served-model-name window-demo --max-num-seqs 1 --max-model-len 2048 \
 --dtype bfloat16 --gpu-memory-utilization 0.80 --no-enable-prefix-caching --language-model-only "${extra[@]}"
