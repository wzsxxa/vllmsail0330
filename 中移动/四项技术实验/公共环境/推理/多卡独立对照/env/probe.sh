#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
dev=$1
N=$2
for impl in direct staged;do
  MP13_LIB="$PWD/cache/lib$impl.so" timeout 180 bash env/micro.sh "$dev" src/verify13.py "$impl$N" 32 >"logs/probe_$impl$N.run" 2>&1 || { tail -20 "logs/probe_$impl$N.run"; exit 1; }
done
