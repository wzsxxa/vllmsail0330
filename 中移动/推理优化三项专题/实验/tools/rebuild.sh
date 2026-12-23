#!/usr/bin/env bash
# Rebuild aggregate data and all artifacts in a disposable copy. Leaves the input untouched.
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?请提供新的输出目录}
mode=${2:-full}
case "$mode" in full|tables) ;; *) echo '选择 full 或 tables' >&2;exit 1;;esac
if [[ -e "$out" ]];then echo '目录已经存在' >&2;exit 1;fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
mkdir -p "$out/env" "$out/typeset"
cp "$base/env/report.sh" "$out/env/"
cp "$base/typeset/"*.{py,sh,conf,docx,html} "$out/typeset/"
ln -s "$base/raw" "$out/raw"
for ch in 11 13 20;do
    if [[ -n "${SINGLE_CHAPTER:-}" && "$ch" != "$SINGLE_CHAPTER" ]];then continue;fi
    mkdir -p "$out/typeset/$ch/release"
    cp "$base/typeset/$ch/"*.txt "$base/typeset/$ch/"*.json "$out/typeset/$ch/"
    cp "$base/typeset/$ch/release/inspect.json" "$out/typeset/$ch/release"
done
source "$out/env/report.sh"
for ch in 11 13 20;do
    if [[ ! -d "$out/typeset/$ch" ]]; then continue;fi
    echo "第 $ch 章"
    python "typeset/ch$ch.py" >"typeset/$ch/generate.log" 2>&1 || { tail -n12 "typeset/$ch/generate.log";exit 1; }
    python - "$base" "$ch" <<'PY'
from pathlib import Path
import sys,json,math
p=Path('typeset')/sys.argv[2]/'ledger.json'
def equal(a,b):
    if type(a)==dict and type(b)==dict:return a.keys()==b.keys()and all(equal(a[k],b[k])for k in a)
    if type(a)==list and type(b)==list:return len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
    if isinstance(a,(int,float))and isinstance(b,(int,float)):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
    return a==b
a,b=[json.loads(k.read_text())for k in (Path(sys.argv[1])/p,p)]
if not equal(a,b):
    raise RuntimeError([(k,x)for k in ('charts','tables','fields')for x in a[k]if not equal(a[k][x],b[k].get(x))])
print('已核对',len(b['tables']),'张表和',len(b['charts']),'幅插图的数据')
PY
    if [[ "$mode" = full ]];then
        bash typeset/render.sh "$ch" preview final
        python typeset/checkflow.py "typeset/$ch/release"
        python typeset/publication.py "typeset/$ch/release"
    fi
    python typeset/evidence.py "$ch" release
    if [[ "$mode" = full ]]; then
        (
            cd "typeset/$ch/release"
            mkdir -p preview
            bash ../../office.sh --convert-to xlsx --outdir preview evidence.xlsx >preview/save.log 2>&1
        )
        python typeset/verifybook.py "typeset/$ch/release"
    fi
done
if [[ "$mode" = full ]];then
    python typeset/deliver.py 文档 ${SINGLE_CHAPTER:+"$SINGLE_CHAPTER"}
fi
