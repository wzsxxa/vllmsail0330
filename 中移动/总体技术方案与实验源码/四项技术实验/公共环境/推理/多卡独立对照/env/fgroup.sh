#!/usr/bin/env bash
set -eu
world=$1;tag=$2;dev=$3;suite=$4;seed=$5;reps=$6;quality=${7:-none}
read -r path cut limit < <(python -c "import json;o=json.load(open('raw/final$world.json'));print(o['algorithm'],o['cut'],min(32,o['rows']))")
MP13_LIB="$PWD/cache/lib$path.so" MP13_CUT="$cut" bash env/group.sh "$tag" "$dev" 32 8192 "$suite" "$seed" "$reps" "$limit" "$quality" >"logs/$tag.run" 2>&1
