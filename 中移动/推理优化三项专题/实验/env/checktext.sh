#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
run_pair(){
    local tag=$1 model=$2 port=$3 feature="$4" compare="$5" code=0
    python src/series.py "+$tag $card_ids --port $port --mdl $model $feature"
    python src/series.py "$tag transfertext $compare" || code=$?
    python src/series.py "$tag stop"
    return "$code"
}
mode="--worker-cls cworker.Fused --spec 2"
case "$1" in
  1) card_ids=12
     run_pair x1sv MIDDLE 26631 "$mode" qual:both
     run_pair x1sr MIDDLE 26632 '' qual:both
     run_pair x1lr HYBRID 26633 '' ''
     run_pair x1lv HYBRID 26634 "$mode" '';;
  2) card_ids=14,15
     run_pair x2sr MIDDLE 26635 '' qual:both
     run_pair x2sv MIDDLE 26636 "$mode" qual:both
     run_pair x2lv HYBRID 26637 "$mode" ''
     run_pair x2lr HYBRID 26638 '' '';;
  *) exit 2;;
esac
