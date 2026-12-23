#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p cache
for n in 256 512 1024;do
 nvcc -std=c++17 -O3 -arch=sm_80 --shared -Xcompiler -fPIC -DRS_THREADS="$n" -DGRID_CAP=64 src/staged.cu -o "cache/libmore$n.so"
done
