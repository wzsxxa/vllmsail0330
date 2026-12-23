#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?one idle card}" "${PORT:?local port}" "${SOLO:?zero-based shard index/count}"
part=${SOLO%/*}
unset WQ TQ RHT PROTECT FASTKV EXTENDED LONGTILE PREFILL CAL_TABLE COUNT NATIVE_MM GROUP_ACT
for name in ${ORDER:-orig dual four}; do
  export RUN="solo_${name}_${part}"
  case "$name" in
    orig) bash scripts/run.sh ceval gsm ;;
    dual) WQ=adapt2 TQ=turboquant_4bit_nc RHT=1222 FASTKV=both CAL_TABLE=1 bash scripts/run.sh ceval gsm ;;
    four) WQ=fit4 CAL_TABLE=1 bash scripts/run.sh ceval gsm ;;
    *) exit 3 ;;
  esac
done
