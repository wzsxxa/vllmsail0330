#!/usr/bin/env bash
set -eu
source env/lab.sh
case "$1" in
  6) label=lean6d; seqs='15,16,16,16,16,15';group=4,5,6,7,8,9;port=26466;;
  8) label=lean8d; seqs='11,12,12,12,12,12,12,11';group=4,5,6,7,8,9,10,11;port=26468;;
  *) exit 2;;
esac
export VLLM_PP_LAYER_PARTITION="$seqs"
python src/series.py "+$label $group --port $port --mdl $T/models/main235 --pp $1 --worker-cls moepipe.Lean --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16"
code=0
python src/series.py "$label time:strong" "$label qual:ceval" || code=$?
python src/series.py "$label stop"
exit "$code"
