#!/bin/bash
# Cap the kernel's dirty pages on the v0.4 host for the 04 leg (runbook §3.4), and restore them.
# usage: sudo bash dirty-cap.sh on|off [state file, default /run/rollback-dirty-cap.before]
set -euo pipefail
S=${2:-/run/rollback-dirty-cap.before}
K="vm.dirty_ratio vm.dirty_bytes vm.dirty_background_ratio vm.dirty_background_bytes"
case "${1:-}" in
on)
  if [ ! -f "$S" ]; then              # a second "on" keeps the first run's originals
    [ "$(sysctl -n vm.dirty_bytes)" != 268435456 ] ||
      { echo "the cap is already set but $S is missing: restore the originals by hand" >&2; exit 1; }
    sysctl $K > "$S"
  fi
  sysctl -w vm.dirty_background_bytes=67108864 vm.dirty_bytes=268435456 >/dev/null   # 64 MB / 256 MB
  ;;
off)
  [ -f "$S" ] || { echo "no $S: nothing to restore" >&2; exit 1; }
  v() { awk -v k="$1" '$1==k {print $3}' "$S"; }
  # of each pair the kernel keeps one non-zero; setting it zeroes the other
  if [ "$(v vm.dirty_bytes)" != 0 ]; then sysctl -w vm.dirty_bytes="$(v vm.dirty_bytes)"
  else sysctl -w vm.dirty_ratio="$(v vm.dirty_ratio)"; fi >/dev/null
  if [ "$(v vm.dirty_background_bytes)" != 0 ]; then sysctl -w vm.dirty_background_bytes="$(v vm.dirty_background_bytes)"
  else sysctl -w vm.dirty_background_ratio="$(v vm.dirty_background_ratio)"; fi >/dev/null
  rm -f "$S"
  ;;
*) echo "usage: $0 on|off [state file]" >&2; exit 2 ;;
esac
sysctl $K
