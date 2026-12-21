#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "Usage: MODEL=/path/to/Qwen3.8-27B CUDA_VISIBLE_DEVICES=3 [PORT=18603] bash launch.sh baseline|conservative|fast [--check]"
}
case "${1:-}" in
  baseline) mode=base ;;
  conservative) mode=leanfapostregatetwo ;;
  fast) mode=leanpackviewnormglumvwidehead ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )) || [[ $# == 2 && "$2" != --check ]]; then usage >&2; exit 2; fi
root=$(cd "$(dirname "$0")" && pwd)
: "${MODEL:?Set MODEL to the local BF16 checkpoint directory}"
: "${CUDA_VISIBLE_DEVICES:?Select one idle ZW810E device}"
export PORT=${PORT:-18603}
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ || ! "$PORT" =~ ^[0-9]{1,5}$ ]] ||
   (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
  echo 'Expected one numeric device index and a port from 1 to 65535.' >&2
  exit 2
fi
MODEL=$(python "$root/check_model.py" "$MODEL")
export MODEL CUDA_VISIBLE_DEVICES
command -v vllm >/dev/null
echo "$1 ($mode), device $CUDA_VISIBLE_DEVICES, http://127.0.0.1:$PORT/v1, model window-demo"
if [[ ${2:-} == --check ]]; then exit 0; fi
cd "$root/round2"
unset REPLAY STRESS HELDOUT TEST_OP
export SERVE_ONLY=1
exec bash serve.sh "$mode-manual$$"
