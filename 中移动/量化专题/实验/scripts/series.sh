#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}
export PORT=${PORT:?}
for entry in "$@"; do
  IFS=/ read -r RUN WQ TQ RHT <<<"$entry"
  export RUN WQ TQ RHT
  echo "starting $entry"
  bash scripts/run.sh speed ceval || echo "check $entry"
done
