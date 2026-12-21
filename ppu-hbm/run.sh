#!/usr/bin/env bash
# Use one physical PPU only. Never replace the checked-in measurements.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
[[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]] || {
    echo "Select one idle physical PPU using CUDA_VISIBLE_DEVICES" >&2
    exit 2
}
mkdir -p "$root/.local"
dest=$(mktemp -d "$root/.local/run.XXXXXXXX")
echo "Measurements will be written to $dest/results"
cd "$dest"
mkdir results
export PYTHONDONTWRITEBYTECODE=1
case "${1:-direct}" in
    direct|full|quick) ;;
    *) echo "Usage: bash run.sh [quick|direct|full]" >&2; exit 2 ;;
esac
if [[ "${1:-direct}" == full ]]; then
    for mode in bf16 xor fp32; do python "$root/scan.py" "$mode"; done
    for seed in 3541 9277; do python "$root/bandwidth.py" "$seed"; done
    python "$root/partition.py" 4811
    python "$root/footprint.py"
    for seed in 8324 5719; do python "$root/model_shapes.py" "$seed"; done
    for seed in 4800 6851; do python "$root/model_shapes.py" "$seed" --direct; done
    python "$root/large_scan.py"
    for seed in 1008 9153; do python "$root/steady.py" "$seed"; done
    for seed in 4130 5891; do python "$root/steady.py" "$seed" --wide; done
    for seed in 9600 8321; do python "$root/volatile_read.py" "$seed"; done
fi
if [[ "${1:-direct}" != quick ]]; then
    for seed in 6104 4627; do python "$root/volatile_read.py" "$seed" --extended; done
    for seed in 8252 4171; do python "$root/volatile_read.py" "$seed" --deep; done
fi
python "$root/sustained.py"
python "$root/verify.py" "$dest/results"
