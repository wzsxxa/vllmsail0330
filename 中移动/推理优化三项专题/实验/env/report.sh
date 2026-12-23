#!/usr/bin/env bash
# Standalone report generation. No accelerator, network or external document template.
export T="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$T/typeset:${PYTHONPATH:-}"
export FONTDIR="${FONTDIR:-$T/fonts}"
export MPLCONFIGDIR="$T/cache/mpl" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
mkdir -p "$MPLCONFIGDIR" "$T/cache/fontconfig"
if [[ -n "${REPORT_FONTS_CONF:-}" ]]; then
    export FONTCONFIG_FILE="$REPORT_FONTS_CONF"
else
    python - <<'PY'
from pathlib import Path
from xml.sax.saxutils import escape
import os
p=Path(os.environ['T'])
s=(p/'typeset/sc.conf').read_text().replace('@FONTDIR@',escape(os.environ['FONTDIR'])).replace('@CACHE@',escape(str(p/'cache/fontconfig')))
(p/'cache/fonts.conf').write_text(s)
PY
    export FONTCONFIG_FILE="$T/cache/fonts.conf"
fi
cd "$T"
