#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)

: "${MODEL_PATH:?请设置 MODEL_PATH 为模型目录}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7,8,9,10,11}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MP13_ROWS="${MP13_ROWS:-32}"
export MP13_CUT="${MP13_CUT:-2}"
export MP13_LIB="${MP13_LIB:-$ROOT/cache/libmore256.so}"

exec vllm serve "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "${PORT:-28304}" \
  --served-model-name lab \
  --max-num-seqs 32 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.84 \
  --dtype bfloat16 \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 1 \
  --attention-backend FLASH_ATTN \
  --enable-prefix-caching \
  --language-model-only \
  --worker-cls mpworker.Worker13
