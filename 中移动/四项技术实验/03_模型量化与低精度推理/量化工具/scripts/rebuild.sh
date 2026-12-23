#!/usr/bin/env bash
# Regenerate numerical probes in a fresh independent directory.
set -euo pipefail
: "${MODEL:?absolute checkpoint path}" "${CUDA_VISIBLE_DEVICES:?one idle PPU index}" "${PORT:?private loopback port}" "${1:?pass a new absolute directory}"
script_root=$(cd "$(dirname "$0")" && pwd)
if [[ "$MODEL" != /* || ! -d "$MODEL" || "$1" != /* || -e "$1" ]]; then
    echo 'Use a full path to the checkpoint and a full path to a NEW output folder.' >&2
    exit 2
fi
if [[ "$1" == "$script_root"* || "$1" == "$MODEL"* ]]; then exit 2; fi
unset TQ RHT WQ DENSE TRACE EXTENDED PROTECT FASTKV CAP PROBE COUNT SOLO LONGTILE CAL_TABLE PREFILL GROUP_ACT NATIVE_MM
export OMP_NUM_THREADS=4
mkdir -p "$1/scripts" "$1/results" "$1/runtime/logs"
cp "$script_root"/*.py "$script_root"/*.sh "$1/scripts/"
cp "$script_root"/../results/checkpoint_hybrid.json "$1/results/"
cd "$1"
export Z="$PWD/runtime" PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
python scripts/model_id.py hybrid
RUN=capture CAP=1 bash scripts/run.sh capture
RUN=cal CAP=cal bash scripts/run.sh capture
probe() {
  echo "Starting $1"
  python -u "scripts/$1.py" >"$Z/logs/$1.out" 2>&1 || { tail -30 "$Z/logs/$1.out";return 1; }
}
for step in weight_scan margins artifact smooth aware4 refit4 cal_table groupfit groupcheck kv_eval kv_policy bins edgeskv rotate paged padding browsekv verifykv writecheck mixgrid; do
    probe "$step"
done
python scripts/trace_record.py --device
for mode in sweep micro; do
    python -u scripts/micro.py "$mode" >"$Z/logs/$mode.out"
    grep '^{' "$Z/logs/$mode.out" >"results/$mode.jsonl"
done
for step in boundary intmm large nibble groupmm biggest vendor; do
    probe "$step"
done
python - <<'PY'
from evidence import check_micro,check_operators
check_operators()
print('Numerical run complete', check_micro())
PY
