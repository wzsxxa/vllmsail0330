#!/usr/bin/env bash
# Source this file from a NEW directory made by tools/prepare.py.
export T="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$T/.measurement-root" ]]; then
    echo '请先用 tools/prepare.py 创建独立的实验目录。' >&2
    return 2 2>/dev/null || exit 2
fi
export ARCHIVE="$(cat "$T/.measurement-root")"
export REPO="${REPO:-$(dirname "$(dirname "$(dirname "$ARCHIVE")")")}"
export ROOT="$REPO/中移动"
export HYBRID="${HYBRID:-$T/models/hybrid}"
export SMALL="${SMALL:-$T/models/small}"
export DENSE="${DENSE:-$T/models/dense}"
export MIDDLE="${MIDDLE:-$T/models/middle}"
export DRAFT="${DRAFT:-$T/models/draft}"
if [[ -d "$ARCHIVE/quant/scripts" ]];then defaultquant="$ARCHIVE/quant";else defaultquant="$ROOT/量化专题/实验";fi
export QLAB="${QLAB:-$defaultquant}"
export VLIB="$(python -c 'import importlib.util as u; s=u.find_spec("vllm"); print(list(s.submodule_search_locations)[0] if s else "")')"
export CE="${CE:-$T/datasets/ceval/val.json}"
export GSM="${GSM:-$T/datasets/gsm8k/test.jsonl}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 VLLM_USE_AOT_COMPILE=0
export PYTHONPATH="$T/src:${PYTHONPATH:-}"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}" no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
cd "$T"
