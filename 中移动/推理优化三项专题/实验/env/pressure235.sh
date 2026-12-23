#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
export VLLM_PP_LAYER_PARTITION="15,16,16,16,16,15"
run_capacity(){
    local label=$1 port=$2 worker="$3" code=0
    python src/series.py "+$label 4,5,6,7,8,9 --port $port --mdl $T/models/main235 --pp 6 --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16 $worker"
    python src/series.py "$label pressure235" || code=$?
    python src/series.py "$label stop"
    return "$code"
}
case "${1:-both}" in
   both) run_capacity load6lean 26576 '--worker-cls moepipe.Lean'
         run_capacity load6orig 26577 '';;
   plain) run_capacity load6orig 26577 '';;
   *) exit 2;;
esac
