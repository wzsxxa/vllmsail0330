#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
export VLLM_PP_LAYER_PARTITION="15,16,16,16,16,15"
retest_service(){
    local label=$1 port=$2 worker="$3" code=0
    python src/series.py "+$label 4,5,6,7,8,9 --port $port --mdl $T/models/main235 --pp 6 --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16 $worker"
    python src/series.py "$label order235" || code=$?
    python src/series.py "$label stop"
    return "$code"
}

case "${1:-both}" in
   both) retest_service seq6orig 26578 ''
         retest_service seq6lean 26579 '--worker-cls moepipe.Lean';;
   lean) retest_service seq6lean 26579 '--worker-cls moepipe.Lean';;
   *) exit 2;;
esac
