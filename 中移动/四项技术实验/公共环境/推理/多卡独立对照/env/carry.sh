#!/usr/bin/env bash
# Freeze the same threshold & binary, apply them on an ICN-connected 8-device group.
set -euo pipefail
cd "$(dirname "$0")/.."
export T=$PWD;source env/lab.sh
dev=8,9,10,11,12,13,14,15
read -r path cut < <(python -c "import json;o=json.load(open('raw/final8.json'));print(o['algorithm'],o['cut'])")
MP13_LIB="$PWD/cache/lib$path.so" MP13_CUT="$cut" timeout 220 bash env/micro.sh "$dev" src/verify13.py moved8 32 >logs/probe_moved8.run 2>&1
MP13_LIB="$PWD/cache/lib$path.so" timeout 210 bash env/micro.sh "$dev" src/micro13.py linkfast8 >logs/linkfast8.run 2>&1
bash env/fgroup.sh 8 mp8k "$dev" grid 1 5
bash env/group.sh mp8r "$dev" 32 8192 grid 1 5 standard >logs/mp8r.run 2>&1
