#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
export VLLM_PP_LAYER_PARTITION="15,16,16,16,16,15"
reading_service(){
    local label=$1 port=$2 worker="$3" code=0
    python src/series.py "+$label 4,5,6,7,8,9 --port $port --mdl $T/models/main235 --pp 6 --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16 $worker"
    python src/series.py "$label meter235" || code=$?
    python src/series.py "$label stop"
    return "$code"
}

case "${1:-both}" in
   both) reading_service meter6lean 26580 '--worker-cls moepipe.Lean'
         reading_service meter6orig 26581 '';;
   orig) reading_service meter6orig 26581 '';;
   lean) reading_service meter6lean 26580 '--worker-cls moepipe.Lean';;
   *) exit 2;;
esac
