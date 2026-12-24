#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
mkdir -p cache

# The PPU SDK exposes nvcc. The same flags were used for the recorded experiment.
nvcc -std=c++17 -O3 -arch=sm_80 --shared -Xcompiler -fPIC \
  src/direct.cu -o cache/libdirect.so
nvcc -std=c++17 -O3 -arch=sm_80 --shared -Xcompiler -fPIC \
  src/staged.cu -o cache/libstaged.so
nvcc -std=c++17 -O3 -arch=sm_80 --shared -Xcompiler -fPIC \
  -DRS_THREADS=256 -DGRID_CAP=64 src/staged.cu -o cache/libmore256.so
