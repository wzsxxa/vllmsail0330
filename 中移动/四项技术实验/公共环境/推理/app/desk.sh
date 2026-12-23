#!/usr/bin/env bash
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd)
home="$P/desk"
id="${LAB_UID:-54193}"
D="${LAB_DISPLAY:-:157}"
[[ "$D" =~ ^:[0-9]+$ && "$id" =~ ^[1-9][0-9]*$ && -d "$home" && ! -L "$home" && $(stat -c %u "$home") = "$id" ]]
cd "$home"
drop=(setpriv --reuid="$id" --regid="$id" --clear-groups --no-new-privs)
if [[ "$UID" != 0 ]]; then [[ "$UID" = "$id" ]];drop=(setpriv --no-new-privs);fi
safe=("${drop[@]}" env -i HOME="$home" USER=user LOGNAME=user LANG=C.UTF-8 DISPLAY="$D" XAUTHORITY="$home/.Xauthority" XDG_RUNTIME_DIR="$home/run" PATH="/usr/local/bin:/usr/bin:/bin" XDG_CONFIG_DIRS=/etc/xdg XDG_DATA_DIRS=/usr/local/share:/usr/share)
case "$1" in
  server)
    "${safe[@]}" mkdir -p run Desktop
    "${safe[@]}" chmod 700 run
    "${safe[@]}" touch "$home/.Xauthority"
    printf 'add %s . %s\n' "$D" "$(openssl rand -hex 16)" | "${safe[@]}" xauth -q
    exec "${safe[@]}" Xvfb "$D" -screen 0 1440x900x24 -nolisten tcp -noreset -auth "$home/.Xauthority"
    ;;
  wm) exec "${safe[@]}" openbox --config-file /etc/xdg/openbox/rc.xml ;;
  office)
    [[ "${LAB_PROFILE:-normal}" =~ ^[a-zA-Z0-9_-]+$ ]]
    shift
    exec "${safe[@]}" env SAL_USE_VCLPLUGIN="${LAB_VCL:-gen}" SAL_DISABLE_OPENCL=1 "${DESK_OFFICE:-/usr/bin/soffice}" "-env:UserInstallation=file://$home/${LAB_PROFILE:-normal}" --nologo --norestore --nofirststartwizard "$@"
    ;;
  agent)
    shift
    exec "${safe[@]}" env PYTHONPATH="$P" PYTHONDONTWRITEBYTECODE=1 "${DESK_PY:-/usr/bin/python3}" "$@"
    ;;
  *) exec "${safe[@]}" "$@" ;;
esac
