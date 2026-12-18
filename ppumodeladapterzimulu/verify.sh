#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
plugin_dir=$(mktemp -d)
trap 'rm -rf -- "$plugin_dir"' EXIT
python -m pip install --no-index --no-deps --no-build-isolation --target "$plugin_dir" .
export PYTHONPATH="$plugin_dir${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS=ppu,ppumodeladapter
python tests/verify_gemm.py
