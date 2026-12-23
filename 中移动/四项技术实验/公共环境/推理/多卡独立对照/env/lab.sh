#!/usr/bin/env bash
export T="${T:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${HYBRID:?请提供主模型的完整本地目录}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 VLLM_USE_AOT_COMPILE=0
export PYTHONPATH="$T/src:${PYTHONPATH:-}"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
cd "$T"
