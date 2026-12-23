#!/usr/bin/env bash
set -eu
export CUDA_DEVICE_MAX_CONNECTIONS=16
port=28750
for job in '8,9 c89' '8,10 c810' '10,11 c1011' '8,9,10,11 c8910' '8,10,9,11 c8109'
do
  set -- $job
  export CUDA_VISIBLE_DEVICES=$1
  k=2; if [[ $1 == *,*,* ]];then k=4;fi
  p="${SUFF:-}$2"
  port=$((port+1))
  torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port="$port" --nproc-per-node "$k" src/fabric.py "$p" >logs/collectives_"$p" 2>&1
done
