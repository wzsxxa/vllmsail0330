#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Set MODEL}" "${CUDA_VISIBLE_DEVICES:?Select one idle card}"
export PORT=${PORT:-18603}
run=${1:?Usage: bash run_fa.sh RUN_ID}
if (( $# == 1 )); then set -- "$run" baseline gemv; fi
[[ "$run" =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
mkdir -p .local
if [[ ! -f .local/test.jsonl ]]; then
  curl -fsSL --max-time 90 https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o .local/test.jsonl
fi
echo '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  .local/test.jsonl' | sha256sum -c -
for mode in "${@:2}"; do
  [[ "$mode" == baseline || "$mode" == gemv ]] || exit 2
  export GEMV_TAG="$mode-$run"
  dest=".local/$GEMV_TAG"
  mkdir "$dest"
  python -c "import os,socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('127.0.0.1',int(os.environ['PORT'])))"
  echo "Launching $mode $(date -u)"
  bash serve.sh "$mode" >"$dest/server.log" 2>&1 &
  pid=$!
  stop_service() {
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" || true
  }
  trap stop_service EXIT
  ready=0
  for _ in {1..360}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -n 16 "$dest/server.log"; exit 1; fi
    if curl --noproxy '*' -sf --max-time 2 "http://127.0.0.1:$PORT/health"; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || exit 1
  python bench.py "$GEMV_TAG"
  stop_service
  trap - EXIT
  sleep 5
done
