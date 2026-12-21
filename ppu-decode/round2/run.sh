#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .local
for tag in "$@"; do
  [[ "$tag" =~ ^[a-z0-9_]+(-[a-zA-Z0-9_]+)?$ ]] || exit 2
  mkdir ".local/$tag"
  port=${PORT:-18603}
  [[ "$port" =~ ^[0-9]{1,5}$ ]] || exit 2
  python -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('127.0.0.1', int('$port')))"
  echo "Starting $tag $(date -u)"
  if [[ "${LIVE:-0}" == 1 ]]; then
    bash ../launch.sh "${tag%%-*}" >".local/$tag/server.log" 2>&1 &
  else
    bash serve.sh "$tag" >".local/$tag/server.log" 2>&1 &
  fi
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
  if [[ "${LIVE:-0}" == 1 ]]; then
    python live.py "$tag" --run
  elif [[ "${STRESS:-0}" == 1 ]]; then
    python stress.py "$tag"
  elif [[ "${HELDOUT:-0}" != only ]]; then
    python client.py "$tag"
  fi
  if [[ "${HELDOUT:-0}" != 0 ]]; then
    python heldout.py "$tag" --run
  fi
  stop_service
  trap - EXIT
  sleep 3
done
