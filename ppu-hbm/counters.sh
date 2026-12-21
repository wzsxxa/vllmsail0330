#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]] || exit 2
mkdir -p .local
mode=$1
size=${2:-1024}
pattern=stream_read
if [[ "$mode" != bf16 && "$mode" != xor ]]; then pattern=gemvt_op; fi
[[ "$mode" =~ ^[a-z_]+$ && "$size" =~ ^[1-9][0-9]*$ ]] || exit 2
out=$(mktemp -d .local/counters.XXXXXXXX)/$mode-$size
python -c 'from device import check; check(own=False)'
echo "acu output: $out"
metrics=ppu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes_read.sum.per_second,dram__bytes_write.sum.per_second,dram__bytes_read.sum.pct_of_peak_sustained_elapsed,dram__cycles_elapsed.avg.per_second
acu --clock-control none --cache-control all --check-exit-code yes \
    --kill no --kernel-name "regex:$pattern" --launch-skip 2 --launch-count 3 \
    --metrics "$metrics" --csv --page raw --csv-file "$out.csv" \
    python probe.py "$mode" "$size" > "$out.log" 2>&1

if [[ ! -s "$out.csv" ]] || grep -q 'Abort current profiling' "$out.log"; then
    tail -n 12 "$out.log" >&2
    exit 1
fi
