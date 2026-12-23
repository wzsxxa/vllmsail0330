#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
place=$1
cards=$2
port=$3
# Left rotation for single, right rotation for double. All three routes start once per position.
for i in 0 1 2;do
  options=(0 2 3)
  for j in 0 1 2;do
    k=$(( (3+j+(place==1?i:3-i))%3 ))
    steps=${options[$k]}
    tag=h${place}b${i}m$steps
    extra=''
    quality=''
    if [[ $steps != 0 ]]; then extra="--spec $steps --worker-cls cworker.Fused";fi
    if [[ $i = 2 && $steps = 3 ]];then quality='qual:both'; fi
    python src/series.py "+$tag $cards --port $port $extra | hold:$i $quality stop"
  done
done
