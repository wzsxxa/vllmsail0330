#!/usr/bin/env bash
set -euo pipefail
export T="$(cd "$(dirname "$0")/.." && pwd)"
source "$T/env/report.sh"
cd "$T"
cd "$T/typeset/$1"
shift
export OUT="${1:-run}"
mode="${2:-proof}"
python ../layout.py
function pdf_export() {
    bash ../office.sh --convert-to pdf --outdir "$1" "$1/chapter.docx" >"$1/office.log" 2>&1
    if [ ! -s "$1/chapter.pdf" ];then tail -n4 "$1/office.log";return 1;fi
    python ../where.py "$1"
}
pdf_export "$OUT"
if [[ $mode == final ]];then
    python ../seal.py "$OUT" release pack >"$OUT/seal.log" 2>&1
    pdf_export release
fi
