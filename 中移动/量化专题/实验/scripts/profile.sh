#!/bin/bash
set -eu
export TRACE=1
for item in pr0/ pr8/w8 pr1/adapt pr2/adapt2 pr4/w4; do
  IFS=/ read -r RUN WQ <<<"$item"
  export RUN WQ
  echo "$RUN"
  bash scripts/run.sh trace || echo "check $RUN"
done
