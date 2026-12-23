#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
n=$1;dev=$2
for size in 1024 512 256;do
   MP13_LIB=$PWD/cache/libmore$size.so timeout 200 bash env/micro.sh "$dev" src/micro13.py "more${size}_$n" >"logs/more${size}_$n.run" 2>&1 || { tail -15 "logs/more${size}_$n.run";exit 2; }
done
