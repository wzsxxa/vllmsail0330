#!/usr/bin/env bash
# Run a private local instance; stop the instance we started even after a client error.
set -euo pipefail
cd "$(dirname "$0")/.."
export Z="${Z:-$PWD/runtime}"
mkdir -p "$Z/logs"
if [[ -e "results/$RUN/args.txt" ]]; then echo "Choose a fresh run ID"; exit 1; fi
python -c 'import os,socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",int(os.environ["PORT"])))'
bash scripts/serve.sh >"$Z/logs/$RUN.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in $(seq 1 900); do
 if ! kill -0 "$pid" 2>/dev/null; then tail -45 "$Z/logs/$RUN.log"; exit 1; fi
 if curl --noproxy '*' -fs "http://127.0.0.1:$PORT/health" >/dev/null; then
   echo "$RUN ready"
   python -u scripts/client.py "$@"
   exit
 fi
 sleep 2
done
exit 1
