#!/usr/bin/env bash
# Recreate a complete series in an empty work directory. Dedicated PPU devices only.
set -euo pipefail
cd "$(dirname "$0")/.."
export T=$PWD
source env/lab.sh
: "${CE:?请提供 C-Eval 验证集 JSON}"
: "${GSM:?请提供 GSM8K 测试集 JSONL}"
[[ -f "$CE" && -f "$GSM" && -f "$HYBRID/model.safetensors.index.json" ]] || exit 2
if [[ -e raw ]];then echo "只在全新的实验副本中运行，不能覆盖已有记录" >&2;exit 2;fi
if [[ -n ${MP13_ROWS:-}${MP13_LIB:-}${MP13_CUT:-} ]];then echo "请先清除已有的归约覆盖设置" >&2;exit 2;fi
mkdir -p raw logs cache
python src/inventory13.py
ppu-smi topo -m >raw/topology.txt
python src/topology13.py
python - <<'PY'
import json
from pathlib import Path
one,two=[json.loads(Path('raw',key+'.json').read_bytes())for key in ('connected','separated')]
assert one['components']==[list(range(8,16))] and two['groups']==[[4,5,6,7],[8,9,10,11]]
PY
bash env/compile.sh
bash env/stage.sh
bash env/variants.sh
bash env/large.sh
ms=4,5,6,7,8,9,10,11
mp=8,9,10,11,12,13,14,15
four=2,3,14,15
two=2,3
pair=4,5,6,7/8,9,10,11
paired(){ bash env/group.sh "$@" >"logs/$1.run" 2>&1; }
micro(){ MP13_LIB="$PWD/cache/lib$3.so" timeout 210 bash env/micro.sh "$1" src/micro13.py "$2" >"logs/$2.run" 2>&1; }
initial_configuration(){
    local n=$1
    read -r algo cut limit < <(python -c "import json;o=json.load(open('raw/tuned$n.json'));print(o['algorithm'],o['cut'],o['rows'])")
    shift
    MP13_LIB="$PWD/cache/lib$algo.so" MP13_CUT=$cut paired "$@" "$limit" both
}
micro "$two" in2 direct
paired mp2a "$two" 32 8192 base 1 5 standard
paired mp2d "$two" 32 8192 base 1 5 4
bash env/dp.sh md2 "$two" base
bash env/single.sh mt2 "$two" 4 4 221
micro 12,13 stage2 staged
bash env/probe.sh 12,13 2
bash env/geometry.sh 2 12,13
bash env/more.sh 2 12,13
MP13_LIB="$PWD/cache/libstage512.so" MP13_CUT=2 bash env/micro.sh 12,13 src/verify13.py tuned2 32
paired mp4a 4,5,6,7 32 8192 grid 1 5 standard both
bash env/dp.sh md4 4,5,6,7 dense
bash env/single.sh mt4 4,5,6,7 4 6 222
paired mp8a "$mp" 32 8192 grid 1 5 standard both
micro 8,9,10,11 in4 direct
micro "$mp" in8 direct
paired mp44a 8,9,10,11/12,13,14,15 16 4096 grid 1 5 standard both
paired ms4a "$four" 32 8192 grid 1 5 standard
micro "$four" out4 direct
micro "$four" stage4 staged
bash env/probe.sh "$four" 4
python tools/pick13.py 4 --write
MP13_LIB="$PWD/cache/libstaged.so" paired ms4k "$four" 32 8192 grid 1 5 32 both
bash env/tuning.sh 4 "$four"
initial_configuration 4 ms4u "$four" 32 8192 grid 1 5
paired ms4b "$four" 32 8192 check 27 7 standard both
bash env/optimized.sh 4 "$four"
bash env/fgroup.sh 4 ms4f "$four" grid 1 5 both
paired ms4c "$four" 32 8192 check 59 7 standard
python -u src/withdraw13.py ms22 28426
micro "$ms" out8 direct
paired ms8a "$ms" 32 8192 grid 1 5 standard both
micro "$ms" stage8 staged
bash env/probe.sh "$ms" 8
paired ms8d "$ms" 32 8192 grid 1 5 12 both
python tools/pick13.py 8 --write
bash env/tuning.sh 8 "$ms"
bash env/optimized.sh 8 "$ms"
bash env/fgroup.sh 8 ms8k "$ms" grid 1 5 both
paired ms44a "$pair" 16 4096 grid 1 5 standard both
python tools/site13.py --register
python tools/sweep13.py --register
paired ms44b "$pair" 16 4096 check 27 7 standard
paired ms8b "$ms" 32 8192 check 27 7 standard
bash env/recheck.sh ms8kb 27
bash env/dp.sh md8 "$ms" grid
bash env/recheck.sh ms8kc 59
paired ms8c "$ms" 32 8192 check 59 7 standard
paired ms44c "$pair" 16 4096 check 59 7 standard
micro 4,5,6,7 link4 staged
micro "$mp" link8 staged
bash env/carry.sh
bash env/validate13.sh
python tools/check13.py --record
