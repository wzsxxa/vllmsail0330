#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model_dir="$PWD/randomlm"
if [[ ! -s "$model_dir/model.safetensors" || ! -s "$model_dir/tokenizer.json" || ! -s "$model_dir/tokenizer_config.json" ]]; then
    python randomlm/generate_weights.py
fi
plugin_dir=$(mktemp -d)
trap 'rm -rf -- "$plugin_dir"' EXIT
python -m pip install --no-index --no-deps --no-build-isolation --target "$plugin_dir" .
export PYTHONPATH="$plugin_dir${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS=ppu,ppumodeladapter
vllm serve "$model_dir" \
    --served-model-name randomlm --host 127.0.0.1 --port "${PORT:-8000}" \
    --tensor-parallel-size 1 --max-model-len 2048 --max-num-seqs 16 \
    --gpu-memory-utilization 0.15 --dtype bfloat16 --enforce-eager "$@"
