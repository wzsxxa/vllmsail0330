#!/usr/bin/env bash
# Rerun with the original question and strict scorer. Record numeric candidates as separate evidence.
set -euo pipefail
source env/lab.sh
card=$1
python src/residue.py
python src/series.py "+fmtSparse $card --mdl models/ds16 --auto-attn --port 26612 | residue:sparseFull stop"
python src/series.py "+fmtDense $card --mdl models/gl9 --port 26622 | residue:denseFull stop"
python src/series.py "+fmtText $card --mdl models/k16text --auto-attn --language-model-only --port 26632 | residue:textFull stop"
