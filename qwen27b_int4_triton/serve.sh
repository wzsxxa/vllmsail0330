#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?请设置 MODEL 为本地 Qwen3.8-27B 的 BF16 模型目录}"
: "${CUDA_VISIBLE_DEVICES:?请选择一张空闲卡}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]]; then
    echo '这个例子使用单卡，请给 CUDA_VISIBLE_DEVICES 指定一个卡号。' >&2
    exit 2
fi
if [[ ! -f "$MODEL/config.json" ]]; then
    echo "找不到 $MODEL/config.json" >&2
    exit 2
fi
MODEL="$(cd -- "$MODEL" && pwd -P)"

# 仅把本目录放到 Python 搜索路径最前面，Worker 子进程也能导入 qwen_int4。
cd -- "$(dirname -- "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_AOT_COMPILE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# 先由原加载器读 BF16。INT4 转换由 Int4Worker.load_model 在加载后执行。
exec vllm serve "$MODEL" \
    --host 127.0.0.1 --port "${PORT:-18640}" --served-model-name qwen27b-int4 \
    --worker-cls qwen_int4.worker.Int4Worker \
    --dtype bfloat16 --tensor-parallel-size 1 --language-model-only \
    --attention-backend FLASH_ATTN --no-enable-prefix-caching \
    --max-model-len 4608 --max-num-batched-tokens 4608 --max-num-seqs 16 \
    --gpu-memory-utilization 0.84
