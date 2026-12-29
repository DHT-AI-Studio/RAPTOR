#!/bin/sh
# Records the sha256 of this sidecar's newest archive in $DEST/SHA256SUMS-<prefix> (`sha256sum`
# format) and drops the lines of archives no longer there. Run by every backup sidecar right
# after its archive is in place: offen's copy-post hook (02/03/06/24), nfs-freeze-archive.sh (01).
# Only the newest: older unrecorded ones are build.py --seal-backups' job, which hashes outside
# the lock -- a first run over 30 days of archives would hold the backup run for hours.
# POSIX sh: offen's image has busybox only. build.py reads every SHA256SUMS-* file.
set -eu

DEST="${BACKUP_LOCAL_ARCHIVE_PATH:-/archive}"
PREFIX="${BACKUP_PRUNING_PREFIX:?BACKUP_PRUNING_PREFIX must be set}"
SUMS="$DEST/SHA256SUMS-${PREFIX%-}"

cd "$DEST"
exec 9>>"$SUMS.lock"
# build.py --seal-backups takes the same lock; busybox flock has no -w, so poll for up to 120 s
tries=0
until flock -n 9; do
    tries=$((tries + 1))
    [ "$tries" -lt "${BACKUP_SEAL_LOCK_WAIT:-120}" ] || { echo "backup-seal: $SUMS.lock busy -- not recorded" >&2; exit 1; }
    sleep 1
done
touch "$SUMS"
TMP="$SUMS.tmp"
: > "$TMP"
while IFS= read -r line; do
    [ -e "${line#*  }" ] && printf '%s\n' "$line" >> "$TMP"
done < "$SUMS"
added=0
newest=""
for f in "$PREFIX"*.tar.gz*; do      # the names carry their timestamp: the glob sorts them
    [ -f "$f" ] && newest="$f"
done
if [ -n "$newest" ] && ! sed 's/^[0-9a-f]\{64\}  //' "$TMP" | grep -qxF -- "$newest"; then
    sha256sum -- "$newest" >> "$TMP"
    added=1
fi
mv -f "$TMP" "$SUMS"
echo "backup-seal: $added new archive(s) recorded in $SUMS"
