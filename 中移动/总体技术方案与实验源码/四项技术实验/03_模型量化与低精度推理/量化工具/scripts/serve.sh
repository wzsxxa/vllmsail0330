#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?choose one idle PPU}" "${MODEL:?local checkpoint directory}" "${PORT:?free loopback port}" "${RUN:?unique run name}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ && "$PORT" =~ ^[0-9]+$ && "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]]
export Z="${Z:-$PWD/runtime}" VLLM_USE_AOT_COMPILE=0
export VLLM_CACHE_ROOT="$Z/cache/$RUN" PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}" OMP_NUM_THREADS=4
export OUTDIR="$PWD/results/$RUN"
if [[ -e "$OUTDIR/args.txt" ]]; then echo "Choose a fresh run ID"; exit 1; fi
mkdir -p "$OUTDIR" "$Z/raw" "$Z/logs"
extra=()
if [[ -n "${WQ:-}" || -n "${CAP:-}" || -n "${RHT:-}" || -n "${PROBE:-}" ]]; then extra+=(--worker-cls worker.LabWorker); fi
if [[ -n "${TRACE:-}" ]]; then extra=(--worker-cls profile_run.TraceWorker); fi
if [[ -n "${CAP:-}" ]]; then extra+=(--enforce-eager); fi
if [[ -n "${TQ:-}" ]]; then
  extra+=(--kv-cache-dtype "$TQ")
  if [[ -n "${PROTECT:-}" ]]; then
    extra+=(--kv-cache-dtype-skip-layers 47 51 55 59)
  else
    extra+=(--attention-backend TURBOQUANT)
  fi
else
  extra+=(--attention-backend FLASH_ATTN)
fi
for v in CUDA_VISIBLE_DEVICES RUN WQ CAP TQ RHT PROTECT EXTENDED FASTKV PROBE LONGTILE PREFILL CAL_TABLE SOLO GROUP_ACT NATIVE_MM; do echo "$v=${!v-}"; done | tee "$OUTDIR/args.txt"
sha256sum "$MODEL"/config.json "$MODEL"/model.safetensors.index.json | sed 's|  .*/|  |' >> "$OUTDIR/args.txt"
if [[ -z "${DENSE:-}" ]]; then extra+=(--language-model-only); fi
maxlen=4608
if [[ -n "${EXTENDED:-}" ]]; then maxlen=32832; fi
budget=${PREFILL:-4608}
exec vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name zq16  --max-num-seqs 16 --max-model-len "$maxlen" --max-num-batched-tokens "$budget"  --dtype bfloat16 --gpu-memory-utilization 0.84 --no-enable-prefix-caching  "${extra[@]}"
