#!/bin/bash
# sudo bash install.sh [build.py module selection]   e.g. -e 16,17,19,20 (the default) or -m 01,02,03
# sudo bash install.sh --remove
set -euo pipefail
UNIT=/etc/systemd/system/raptor-autostart.service
HERE=$(cd "$(dirname "$0")" && pwd)
MOD=$(cd "$HERE/../modules" && pwd)

[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }

if [ "${1:-}" = "--remove" ]; then
  systemctl disable --now raptor-autostart.service 2>/dev/null || true
  rm -f "$UNIT"
  systemctl daemon-reload
  echo "removed $UNIT"
  exit 0
fi

ARGS="${*:--e 16,17,19,20}"
case "$ARGS" in
  -e\ *|-m\ *) ;;
  *) echo "expected -e <ids> or -m <ids>, got: $ARGS" >&2; exit 1 ;;
esac
case "$ARGS" in
  *[!-a-z0-9,\ ]*) echo "module selection may only hold -e/-m, ids and commas: $ARGS" >&2; exit 1 ;;
esac

PY=$(command -v python3) || { echo "python3 not found" >&2; exit 1; }
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "$PY is older than 3.10" >&2; exit 1; }
[ -f "$MOD/build.py" ] || { echo "no build.py in $MOD" >&2; exit 1; }

mkdir -p "$MOD/logs"
sed -e "s#@MODULES_DIR@#$MOD#" -e "s#@PYTHON@#$PY#" -e "s#@BUILD_ARGS@#$ARGS#" \
    -e "s#@LOG@#$MOD/logs/autostart.log#" "$HERE/raptor-autostart.service" > "$UNIT"
systemctl daemon-reload
systemctl enable raptor-autostart.service >/dev/null
echo "installed $UNIT"
echo "  runs: $PY build.py --restart $ARGS  (in $MOD)"
echo "  run it now:  sudo systemctl start raptor-autostart"
echo "  log:         journalctl -u raptor-autostart -f   or   $MOD/logs/autostart.log"
