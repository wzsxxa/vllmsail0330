#!/usr/bin/env bash
# Rebuild the Word file, PDF, and workbook in a new directory.
set -euo pipefail
cd "$(dirname "$0")"
: "${1:?Please pass an absolute path to a NEW directory.}"
if [[ "$1" != /* || -e "$1" ]]; then echo "New absolute path required";exit 2;fi
export PYTHONDONTWRITEBYTECODE=1 Z="$1" OUT=chapter
mkdir -p "$Z/lo_xlsx" "$Z/fontcache"
export MPLCONFIGDIR="$Z/fontcache"
export LC_ALL=C.UTF-8
office="${OFFICE:-libreoffice}"
python -B - <<'PY'
from fontpack import *
for family in ['Noto Sans CJK SC','Noto Serif CJK SC']:
    for wt in ['Regular','Bold']:
        path,idx=lookup(family,wt)
        f=TTFont(path,fontNumber=idx,recalcTimestamp=False)
        if f['name'].getDebugName(1)!=family:raise RuntimeError(family+' font missing')
        f.save(z/(family.replace(' ','')[:-2]+'-'+wt+'.otf'))
PY
python -B build.py
python -B fontpack.py
python -B workbook.py
profile=$(python -c 'from pathlib import Path;import os;print((Path(os.environ["Z"])/"profile").as_uri())')
"$office" "-env:UserInstallation=$profile" --headless --convert-to pdf --outdir "$Z" "$Z/chapter.editable.docx"
cp "$Z/chapter.editable.pdf" "$Z/chapter.pdf"
python -B finalize.py
python -B extract.py
python -B reader.py
"$office" "-env:UserInstallation=$profile" --headless --convert-to xlsx --outdir "$Z/lo_xlsx" "$Z/chapter.xlsx"
python -B checkbook.py --calc
python -B audit_print.py
printf 'Files written to %s\n' "$Z"
