#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
n=$1;dev=$2
for size in 256 512 1024;do
  MP13_LIB=$PWD/cache/libstage$size.so timeout 200 bash env/micro.sh "$dev" src/micro13.py "tile${size}_$n" >"logs/tile${size}_$n.run" 2>&1 || { tail -15 "logs/tile${size}_$n.run";exit 2; }
done
