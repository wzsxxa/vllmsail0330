#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
python - <<'PY'
from pathlib import Path
import json
p=Path('models/main235')
f=json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
shards=sorted(set(f.values()))
assert len(shards)==118 and all((p/s).is_file()for s in shards)
repo={r['Path']:r for r in json.loads((p.parent/'main235.json').read_text())['Data']['Files']}
assert all((p/t).stat().st_size==repo[t]['Size']for t in shards)
print(len(shards),sum((p/s).stat().st_size for s in shards),len(f))
PY
python env/cool.py main235
run_placement(){
    local tag="$1" port="$2" flags="$3"
    local placement="4,5,6,7,8,9,10,11"
    python src/series.py "+$tag $placement --port $port --mdl $T/models/main235 --auto-attn --length 8192 --mem .84 --budget 4096 --nseq 16 $flags | time:strong time:regular qual:both stop"
}
if [[ "$1" == both || "$1" == tp ]]; then run_placement mainTP 24504 '';fi
if [[ "$1" == both || "$1" == ep ]]; then run_placement mainEP 24514 '--enable-expert-parallel';fi
