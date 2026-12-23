#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
export VLLM_PP_LAYER_PARTITION="15,16,16,16,16,15"
label=bound6lean
code=0
python src/series.py "+$label 4,5,6,7,8,9 --port 26583 --mdl $T/models/main235 --pp 6 --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16 --worker-cls moepipe.Lean"
python src/series.py "$label range235" || code=$?
python src/series.py "$label stop"
exit "$code"
