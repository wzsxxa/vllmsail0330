#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:?mode-run}
mode=${tag%%-*}
[[ "$tag" =~ ^[a-z0-9_]+(-[a-zA-Z0-9_]+)?$ ]] || exit 2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || exit 2
export PYTHONPATH="$PWD:$PWD/../round3:$PWD/..:$PWD/../../ppu-arange:$PWD/../../ppu-profiler${PYTHONPATH:+:$PYTHONPATH}"
export PPU_PROFILE_DIR="$PWD/.local/$tag"
export VLLM_USE_AOT_COMPILE=0 VLLM_CACHE_ROOT="$PWD/.local/cache/$mode"
mkdir -p "$PPU_PROFILE_DIR"
export EXPERIMENT="$mode"
worker=window_worker.WindowWorker
if [[ "$mode" == staticmm || "$mode" == *fixed ]]; then
  export VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING=0 VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE=0
fi
backend=TRITON_ATTN
extra=()
if [[ "$mode" == static* || "$mode" == *fixed ]]; then
  extra=(--compilation-config '{"compile_sizes":[1]}')
fi
case "$mode" in
  base) backend=FLASH_ATTN ;;
  leanfa*) backend=FLASH_ATTN; worker=lab_worker.LabWorker ;;
  triton|static|staticmm) ;;
  pack|staticpack) export TEST_OP=pack; worker=ops_worker.OpsWorker ;;
  *) worker=lab_worker.LabWorker ;;
esac
if [[ -n "${REPLAY:-}" ]]; then
  case "$worker" in
    window_worker.*) worker=replay_worker.CheckWorker ;;
    ops_worker.*) worker=replay_worker.CheckPackWorker ;;
  esac
fi
case "$mode" in
  static|staticmm) worker=static_worker.StaticWorker ;;
  *fixed) worker=static_worker.SpecializedLabWorker ;;
  staticpack) worker=static_worker.StaticPackWorker ;;
esac
if [[ "${SERVE_ONLY:-0}" == 1 ]]; then
  case "$mode" in
    base) worker=vllm.v1.worker.gpu_worker.Worker ;;
    *fixed) worker=serve_worker.FixedServeWorker ;;
    *) worker=serve_worker.ServeWorker ;;
  esac
else
  echo $$ >"$PPU_PROFILE_DIR/pid"
fi
exec vllm serve "${MODEL:?path to Qwen3.8-27B}" \
  --host 127.0.0.1 --port "${PORT:-18603}" --worker-cls "$worker" \
  --served-model-name window-demo --max-num-seqs 1 --max-model-len 2048 \
  --dtype bfloat16 --gpu-memory-utilization 0.80 --no-enable-prefix-caching \
  --language-model-only --attention-backend "$backend" "${extra[@]}"
