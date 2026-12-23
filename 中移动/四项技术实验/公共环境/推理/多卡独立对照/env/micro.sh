#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export T="$PWD"
source env/lab.sh
dev=$1; shift
export CUDA_VISIBLE_DEVICES=$dev
n=$(tr -dc ',' <<< "$dev" | wc -c)
export GLOO_SOCKET_IFNAME=lo
torchrun --master-addr=127.0.0.1 --master-port=$((28900+${dev%%,*})) --nproc-per-node=$((n+1)) "$@"
