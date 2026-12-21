#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?experiment name}
[[ "$mode" =~ ^(base|out|pack|fa|triton|fresh)(-[a-zA-Z0-9_]+)?$ ]] || exit 2
mkdir -p .local
[[ ! -e ".local/$mode/run0.json" ]] || { echo "Move previous .local/$mode before rerun"; exit 1; }
url="http://127.0.0.1:${PORT:-18528}/health"
if curl --noproxy '*' -sf "$url"; then echo "Port in use"; exit 1; fi
bash serve.sh "$mode" > ".local/$mode.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for _ in {1..240}; do
  kill -0 "$pid"
  if curl --noproxy '*' -sf "$url"; then
    python bench.py "$mode"
    exit
  fi
  sleep 2
done
echo "Timed out waiting for vLLM" >&2
exit 1
