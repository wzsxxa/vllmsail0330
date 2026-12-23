#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p cache
nvcc -std=c++17 -O3 -arch=sm_80 --shared -Xcompiler -fPIC src/direct.cu -o cache/libdirect.so
