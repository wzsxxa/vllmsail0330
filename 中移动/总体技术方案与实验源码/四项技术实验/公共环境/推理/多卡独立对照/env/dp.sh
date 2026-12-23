#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export T=$PWD;source env/lab.sh
tag=$1; cards=$2; first=${cards%%,*}
[[ ! -e "raw/$tag" ]]||exit 4
bash env/start.sh "$tag" "$cards" --dp 2 --nseq 16 --budget 4096 --port "$((28500+first))" --cache "native$first" &
p=$!
close_dp(){ if [[ -d raw/$tag ]];then touch "raw/$tag/STOP";fi;wait "$p"||true; }
trap close_dp EXIT
python -u src/parallel13.py "$tag" "$3" --set "$3" --reps 5 --seed 1
if [[ -e "env/extra_$tag.sh" ]];then bash "env/extra_$tag.sh" "$tag";fi
