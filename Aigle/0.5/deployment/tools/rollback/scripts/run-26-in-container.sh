#!/bin/bash
# Run the 26 leg as Module 26's uid in a throwaway container -- for a v0.4 whose MemVID is a docker
# volume (under /var/lib/docker, which that uid cannot reach from the host). Runbook §3.4.
#
#   ROLLBACK_ENV=<file of SRC_* / DST_* / ROLLBACK_* exports> \
#   SRC_MEMVID_DIR=<v0.5 MemVID storage dir on this host> DST_MEMVID_VOLUME=<v0.4 MemVID volume> \
#   WORK_DIR=<dir holding mapping.csv; the 26 reports go to WORK_DIR/reports-26> \
#   [MAPPING_FILE=<mapping, default WORK_DIR/mapping.csv>] \
#   sudo -E bash run-26-in-container.sh [--dry-run] --i-am-on-an-isolated-host
#
# Root: the source/target check stats both trees, and a docker volume's lies under /var/lib/docker.
#
# Optional: MEMVID_UID (default the env file's DST_MEMVID_UID, else 10026), PYTHON_IMAGE (default python:3.12-slim). The tool's
# requirements are installed inside the container on each run, so this host needs network access.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run as root (sudo -E): the source/target check must stat both trees" >&2; exit 2; }
: "${ROLLBACK_ENV:?}" "${SRC_MEMVID_DIR:?}" "${DST_MEMVID_VOLUME:?}" "${WORK_DIR:?}"
TOOL=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${PYTHON_IMAGE:-python:3.12-slim}
# read once, before the env file is sourced: it exports DST_* names too
VOL=$DST_MEMVID_VOLUME UID_ASKED=${MEMVID_UID:-}
docker volume inspect "$VOL" >/dev/null || { echo "no docker volume $VOL" >&2; exit 2; }
# absolute and existing: docker takes a bare name as a new empty volume, a missing path as a new empty dir
SRC=$(realpath -e "$SRC_MEMVID_DIR"); WORK=$(realpath -e "$WORK_DIR")
[ -d "$SRC" ] || { echo "$SRC is not a directory" >&2; exit 2; }
MAP=$(realpath -e "${MAPPING_FILE:-$WORK/mapping.csv}")
[ -f "$MAP" ] || { echo "$MAP is not a file" >&2; exit 2; }
# a bind-type local volume's data is its device option, not its Mountpoint (an nfs device is not a path)
read -r O DEV < <(docker volume inspect -f '{{with .Options}}{{index . "o"}} {{index . "device"}}{{end}}' "$VOL")
if [[ ( ,$O, == *,bind,* || ,$O, == *,rbind,* ) && $DEV == /* ]]; then DST=$(realpath -m "$DEV")
else DST=$(realpath -m "$(docker volume inspect -f '{{.Mountpoint}}' "$VOL")"); fi
# the container sees /src and /dst, so the tool's own same-store refusal cannot fire: check here.
# within: is b, by inode, a or above it (a bind mount of it)? A path it cannot stat counts: fail closed
within() {
  local a=$1 id; id=$(stat -c %d:%i "$2") || return 0
  while :; do [ "$(stat -c %d:%i "$a")" = "$id" ] && return 0; [ "$a" = / ] && return 1; a=$(dirname "$a"); done
}
# canon: where a path lives on its filesystem (catches a bind mount of a subdirectory); one column per call
canon() {
  local m f t; m=$(findmnt -no MAJ:MIN -T "$1") && m=${m// /} && f=$(findmnt -no FSROOT -T "$1") &&
    t=$(findmnt -no TARGET -T "$1") && [ -n "$t" ] || return 1
  local rel=${1#"${t%/}"}; echo "$m:${f%/}${rel:-/}"
}
# overlap NAME_A A NAME_B B: refuse when one holds the other, by path, by inode, or on the filesystem
overlap() {
  local ca cb
  case "$2/" in "$4/"*) echo "$1 is inside $3" >&2; exit 2 ;; esac
  case "$4/" in "$2/"*) echo "$3 is inside $1" >&2; exit 2 ;; esac
  ca=$(canon "$2") && cb=$(canon "$4") || { echo "cannot place $2 / $4 on a filesystem" >&2; exit 2; }
  if within "$2" "$4" || within "$4" "$2" || [[ ${ca%/}/ == "${cb%/}"/* || ${cb%/}/ == "${ca%/}"/* ]]; then
    echo "$1 and $3 share a directory" >&2; exit 2; fi
}
overlap SRC_MEMVID_DIR "$SRC" "$VOL" "$DST"
# the reports and the uid's mapping copy must not land in either store
overlap WORK_DIR "$WORK" SRC_MEMVID_DIR "$SRC"
overlap WORK_DIR "$WORK" "$VOL" "$DST"
set -a
# shellcheck source=/dev/null
. "$ROLLBACK_ENV"
set +a
UID26=${UID_ASKED:-${DST_MEMVID_UID:-10026}}     # the uid the tool checks the run against
[[ $UID26 =~ ^[0-9]+$ ]] || { echo "the MemVID uid must be numeric: $UID26" >&2; exit 2; }
[ ! -L "$WORK/reports-26" ] || { echo "$WORK/reports-26 is a symlink" >&2; exit 2; }
[ ! -e "$WORK/reports-26" ] || [ "$(stat -c %u "$WORK/reports-26")" = "$UID26" ] ||
  { echo "$WORK/reports-26 exists and is not uid $UID26's" >&2; exit 2; }
# that uid's own private copy of the mapping and its report dir; WORK_DIR's mode stays the operator's
docker run --rm -v "$WORK":/work -v "$MAP":/in/mapping.csv:ro "$IMAGE" sh -c '
  install -d -m 700 -o "$1" -g "$1" /work/reports-26 &&
  install -m 600 -o "$1" -g "$1" /in/mapping.csv "/work/.mapping-$1.csv"' prep "$UID26"
trap 'docker run --rm -v "$WORK":/work "$IMAGE" rm -f "/work/.mapping-$UID26.csv"' EXIT
export SRC_MEMVID_ROOT=/src DST_MEMVID_ROOT=/dst DST_MEMVID_UID=$UID26
envs=(); for v in $(compgen -e | grep -E '^(SRC|DST|ROLLBACK)_'); do envs+=(-e "$v"); done
# --network host: the SRC_/DST_ redis URLs are this host's published ports
docker run --rm --network host -u "$UID26:$UID26" -e HOME=/tmp "${envs[@]}" \
  -v "$TOOL":/tool:ro -v "$WORK/.mapping-$UID26.csv":/work/mapping.csv:ro -v "$WORK/reports-26":/work/reports \
  -v "$SRC":/src:ro -v "$VOL":/dst \
  -w /tool "$IMAGE" sh -c '
    pip install -q --disable-pip-version-check --target /tmp/deps -r requirements.txt >/dev/null &&
    PYTHONPATH=/tmp/deps exec python rollback.py replay -m 26 "$@" \
      --mapping /work/mapping.csv --report-dir /work/reports' run26 "$@"
