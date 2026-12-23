#!/usr/bin/env bash
# Keep the stages on the original group. One service at a time, with an independent compile cache.
set -euo pipefail
source env/lab.sh
name=$1
run_stage() {
    local task=$1 group=$2 partition=$3 degree=$4 port=$5
    export VLLM_PP_LAYER_PARTITION="$partition"
    local flags="--port $port --mdl $T/models/main235 --pp $degree --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16"
    python src/series.py "+$task $group $flags"
    local status=0
    python src/series.py "$task time:strong" || status=$?
    if [[ $status = 0 ]];then
        python src/series.py "$task qual:ceval" || status=$?
    fi
    python src/series.py "$task stop"
    return "$status"
}
case "$name" in
  mixed) run_stage main42 4,5,6,7,8,9,10,11 47,47 2 24644 ;;
  dp8) run_stage main8d 4,5,6,7,8,9,10,11 11,12,12,12,12,12,12,11 8 24654 ;;
  even8) run_stage main8e 4,5,6,7,8,9,10,11 12,12,12,11,12,12,12,11 8 24664 ;;
  dp6) run_stage main6d 4,5,6,7,8,9 15,16,16,16,16,15 6 24674 ;;
  *) exit 2 ;;
esac
