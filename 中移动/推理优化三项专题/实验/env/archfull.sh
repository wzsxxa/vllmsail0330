#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
card=$1
run_one() {
   local tag=$1 opts="$2" port=$3
   python src/series.py "+$tag $card --port $port $opts | time:test qual:both stop"
}
run_one denseFull '--mdl models/gl9' 24714
run_one sparseFull '--mdl models/ds16 --auto-attn' 24724
run_one textFull '--mdl models/k16text --auto-attn --language-model-only' 24734
