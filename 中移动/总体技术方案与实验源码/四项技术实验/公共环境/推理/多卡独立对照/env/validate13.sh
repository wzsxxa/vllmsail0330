#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/..";export T=$PWD;source env/lab.sh
dev=4,5,6,7,8,9,10,11
read -r path cut limit < <(python -c "import json;o=json.load(open('raw/final8.json'));print(o['algorithm'],o['cut'],min(32,o['rows']))")
if [[ ! -f raw/length_plan.json ]];then python -B tools/holdout13.py --register;fi
bash env/validate_group.sh vx8 "$dev" 32 8192 standard >logs/vx8.run 2>&1
MP13_LIB="$PWD/cache/lib$path.so" MP13_CUT="$cut" bash env/validate_group.sh vx8k "$dev" 32 8192 "$limit" >logs/vx8k.run 2>&1
bash env/validate_group.sh vx44 4,5,6,7/8,9,10,11 16 4096 standard >logs/vx44.run 2>&1
python -B tools/holdout13.py >logs/validation-summary.json
