#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .local
nvcc -std=c++17 -O3 -arch=sm_80 --shared -Xcompiler -fPIC native.cu -o .local/native.so
