#!/usr/bin/env bash
set -euo pipefail
export SAL_USE_VCLPLUGIN=svp
profile=$(python -c "from pathlib import Path; print((Path.cwd()/'loprof').as_uri())")
exec "${SOFFICE:-soffice}" "-env:UserInstallation=$profile" --headless "$@"
