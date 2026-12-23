#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
n=$1;dev=$2
bash env/geometry.sh "$n" "$dev" >"logs/shape$n.run" 2>&1
read -r path cut limit score < <(python tools/tune13.py "$n" --write)
echo "tuned $n $path $cut $limit $score"
MP13_LIB="$PWD/cache/lib$path.so" MP13_CUT="$cut" timeout 220 bash env/micro.sh "$dev" src/verify13.py "tuned$n" 32 >"logs/probe_tuned$n.run" 2>&1
