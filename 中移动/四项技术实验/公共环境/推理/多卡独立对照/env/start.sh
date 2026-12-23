#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export T="$PWD"
source env/lab.sh
mkdir -p logs raw cache
NAME=$1
python -u src/host.py "$@" >"logs/$NAME.launch" 2>&1
