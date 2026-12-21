#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .local
for tag in "$@"; do
  [[ "$tag" =~ ^[a-z0-9_]+(-[a-zA-Z0-9_]+)?$ ]] || exit 2
  mkdir ".local/$tag"
  port=${PORT:-18603}
  python -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('127.0.0.1', int('$port')))"
  echo "Starting $tag $(date -u)"
  bash serve.sh "$tag" >".local/$tag/server.log" 2>&1 &
  pid=$!
  stop_service() {
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" || true
  }
  trap stop_service EXIT
  ready=0
  for _ in {1..360}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -n 16 ".local/$tag/server.log"; exit 1; fi
    if curl --noproxy '*' -sf --max-time 2 "http://127.0.0.1:$port/health"; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || exit 1
  if [[ "${STRESS:-0}" == 1 ]]; then python stress.py "$tag"; else python client.py "$tag"; fi
  stop_service
  trap - EXIT
  sleep 3
done
