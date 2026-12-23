#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
n=$1;dev=$2
bash env/more.sh "$n" "$dev" >"logs/more$n.run" 2>&1
read -r path cut limit score < <(python tools/refine13.py "$n" --write)
echo "optimized $n $path $cut $limit $score"
MP13_LIB="$PWD/cache/lib$path.so" MP13_CUT="$cut" timeout 220 bash env/micro.sh "$dev" src/verify13.py "optimized$n" "$limit" >"logs/probe_optimized$n.run" 2>&1
