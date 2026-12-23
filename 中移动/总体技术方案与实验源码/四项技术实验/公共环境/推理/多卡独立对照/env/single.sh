#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/..";export T=$PWD;source env/lab.sh
tag=$1;cards=$2;first=${cards%%,*}
[[ ! -e raw/$tag ]]|| exit 1
bash env/start.sh "$tag" "$cards" --nseq 32 --budget 8192 --port "$((28600+first))" --cache "mp_$((${1:2:1}-1))_32_8192_$first" &
p=$!
finish(){ if [[ -d raw/$tag ]];then touch "raw/$tag/STOP";fi;wait "$p"||true; }
trap finish EXIT
python -u src/native13.py "$tag" one "$3" "$4" "$5" one
