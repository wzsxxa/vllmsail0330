#!/usr/bin/env bash
# Rebuild the revised chapter and briefing in a new output directory.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
export ROOT=$(cd "$source_dir/.." && pwd)
out=${1:?请指定新建的输出目录}
mkdir -- "$out"
out=$(cd "$out" && pwd)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/cache/mpl"
export PYTHONPATH="$out:$ROOT/编排${PYTHONPATH:+:$PYTHONPATH}"
export FONTDIR="${FONTDIR:-/usr/share/fonts}"
if [ -n "${REPORT_FONTS_CONF:-}" ];then
 export FONTCONFIG_FILE=$REPORT_FONTS_CONF
fi
cp "$source_dir"/*.py "$source_dir"/*.txt "$source_dir"/*.json "$out/"
cp -R "$source_dir/graphs" "$source_dir/today" "$out/"
cd "$out"
if [ "${REDRAW:-0}" = 1 ]; then
 python figures.py
 python extra.py
fi
python rounding.py > calculated.json
python -c 'import json;assert json.load(open("rounding.json"))==json.load(open("calculated.json"))'
function export_pdf() {
 local file=$1
 local profile
 profile=$(python -c "from pathlib import Path;print((Path.cwd()/'profile').as_uri())")
 SAL_USE_VCLPLUGIN=svp "${SOFFICE:-soffice}" "-env:UserInstallation=$profile" --headless --convert-to pdf --outdir "$(dirname "$file")" "$file"
 test -s "${file%.docx}.pdf"
}
OUT=proof python layout.py
export_pdf proof/chapter.docx
python where.py proof
python seal.py proof packedfont embed
export_pdf packedfont/chapter.docx
python where.py packedfont
python qa.py packedfont
python booklet.py
python -c 'from booktest import verify; assert not verify("packedfont/records.xlsx")'
python daily_report.py
ONEPAGE='' python daily_word.py
ONEPAGE=1 python daily_word.py
export_pdf today/brief.docx
export_pdf today/one/brief.docx
python daily_verify.py
