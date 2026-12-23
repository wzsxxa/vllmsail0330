#!/bin/bash
set -euo pipefail
export DENSE=1
for entry in db/ d8/d8 d4/d4; do
  IFS=/ read -r RUN WQ <<<"$entry"
  export RUN WQ
  echo "$RUN"
  bash scripts/run.sh speed ceval || echo "check $RUN"
done
