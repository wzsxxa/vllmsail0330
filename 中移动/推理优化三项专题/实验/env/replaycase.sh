#!/usr/bin/env bash
# Run after preparing source files. This does not need model outputs or a display.
set -euo pipefail
cd "$T"
key="review$(openssl rand -hex 8)"
echo "$key"
export LAB_VCL=svp LAB_PROFILE="$key-lo"
bash app/desk.sh office --headless "--accept=pipe,name=$key;urp;StarOffice.ComponentContext" --nodefault &
office=$!
bash app/desk.sh agent "$T/app/command_cases.py" "$key"
wait "$office"
"${SCORE_PY:-python}" app/command_score.py "$key"
