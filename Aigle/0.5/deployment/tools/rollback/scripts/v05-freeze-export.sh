#!/bin/bash
# v0.5-host side of a rollback (runbook §3.1-3.4): freeze writes, export the Keycloak realm + MemVID tree.
# usage: bash v05-freeze-export.sh freeze <.env> | export <.env> [out dir] | thaw <.env> --rehearsal  (runbook §3.3)
set -euo pipefail
MODE=${1:?freeze|export|thaw}; ENVF=${2:?path to the v0.5 deployment/modules/.env}
[ -f "$ENVF" ] || { echo "no such env file: $ENVF" >&2; exit 1; }
val() { sed -n "s/^$1=//p" "$ENVF" | tail -1 | sed 's/[[:space:]]#.*//; s/[[:space:]]*$//; s/^["'\'']//; s/["'\'']$//'; }
VER=$(val RAPTOR_VERSION)
GW=${V05_GATEWAY:-http://localhost:$(val PORT_API_GATEWAY)}
STATE=${XDG_STATE_HOME:-$HOME/.local/state}/raptor-rollback-ingress-stopped
cenv() { docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" | sed -n "s/^$2=//p"; }

token() {   # what module 13's compose passes to the gateway as GATEWAY_INTERNAL_ADMIN_TOKEN
  local t; t=$(val NFS_BACKUP_GATEWAY_INTERNAL_TOKEN)
  [ -n "$t" ] || t=$(cenv "raptor-api-gateway-$VER" GATEWAY_INTERNAL_ADMIN_TOKEN 2>/dev/null || true)
  [ -n "$t" ] || { echo "no gateway internal token (NFS_BACKUP_GATEWAY_INTERNAL_TOKEN)" >&2; exit 1; }
  printf '%s' "$t"
}
maint() {   # token on stdin, not on the command line
  printf 'X-Internal-Token: %s\n' "$TOKEN" | curl -sS -H @- "${@:2}" "$GW/admin/maintenance/$1"
}

case "$MODE" in freeze|thaw) TOKEN=$(token) ;; esac
case "$MODE" in
freeze)
  for c in ${INGRESS_CONTAINERS:-}; do
    docker stop "$c" >/dev/null || { echo "could not stop ingress $c -- NOT frozen" >&2; exit 1; }
    mkdir -p "$(dirname "$STATE")"; echo "$c" >> "$STATE"; echo "stopped ingress: $c"
  done
  code=$(maint "enable?ttl_seconds=${FREEZE_TTL:-3600}" -X POST -o /dev/null -w '%{http_code}')
  [ "$code" = 200 ] || { echo "maintenance enable: HTTP $code -- NOT frozen" >&2; exit 1; }
  echo "frozen at $(date -u +%FT%TZ) (record it: the rollback's cut point); status: $(maint status)"
  P=$(val PORT_PROMETHEUS)
  curl -s "http://localhost:${P:-9090}/api/v1/query" --data-urlencode 'query=sum by (consumergroup) (kafka_consumergroup_lag)' |
    python3 -c 'import json,sys
r = json.load(sys.stdin)["data"]["result"]
busy = {x["metric"].get("consumergroup"): x["value"][1] for x in r if float(x["value"][1]) > 0}
print("kafka lag:", "0 in all %d groups" % len(r) if r and not busy else busy or "no series -- check §3.2 by hand")' 2>/dev/null ||
    echo "kafka lag: Prometheus not reachable -- check §3.2 by hand"
  ;;
export)
  OUT=${3:-./v05-export}
  [ ! -e "$OUT" ] || { echo "$OUT exists: move it away first" >&2; exit 1; }
  KDB=raptor-keycloak-db-$VER; KC=raptor-keycloak-$VER; MEM=raptor-memory-service-$VER
  REALM=$(val KEYCLOAK_REALM); REALM=${REALM:-dhtsolution}
  NET=$(docker inspect -f '{{range $n, $_ := .NetworkSettings.Networks}}{{$n}} {{end}}' "$KDB" | awk '{print $1}')
  IMG=$(docker inspect -f '{{.Config.Image}}' "$KC")
  umask 077; mkdir "$OUT" "$OUT/kc-export"; chmod 777 "$OUT/kc-export"; ABS=$(realpath "$OUT")
  ENVKC=$(mktemp)
  # on any exit: the export is written as the Keycloak image's uid -- hand it back, private
  trap 'rm -f "$ENVKC"; docker run --rm --pull=never -u 0 --entrypoint sh -v "$ABS:/o" "$IMG" \
    -c "chown -R $(id -u):$(id -g) /o && chmod -R go-rwx /o" || echo "could not lock down $OUT: do it by hand" >&2' EXIT
  printf 'KC_DB=postgres\nKC_DB_URL=jdbc:postgresql://%s:5432/%s\nKC_DB_USERNAME=%s\nKC_DB_PASSWORD=%s\n' "$KDB" "$(cenv "$KDB" POSTGRES_DB)" "$(cenv "$KDB" POSTGRES_USER)" "$(cenv "$KDB" POSTGRES_PASSWORD)" > "$ENVKC"  # trufflehog:ignore
  # a one-shot container against the database, never kc.sh inside the running Keycloak (§3.4)
  docker run --rm --pull=never --network "$NET" --env-file "$ENVKC" -v "$ABS/kc-export:/export" "$IMG" \
    export --dir /export --realm "$REALM" --users different_files 2>&1 | tail -2
  n=$(find "$OUT/kc-export" -name "$REALM-*.json" | wc -l)
  [ "$n" -gt 0 ] || { echo "the Keycloak export wrote no $REALM-*.json" >&2; exit 1; }
  if docker inspect "$MEM" >/dev/null 2>&1; then
    docker exec "$MEM" sh -c 'tar -C "${MEM_STORAGE_ROOT:-/mnt/memvid-storage}" -cf - .' > "$OUT/memvid.tar"
    mv="memvid.tar: $(du -h "$OUT/memvid.tar" | cut -f1); on the v0.4 host, as root: tar --numeric-owner -xf memvid.tar -C <SRC_MEMVID_DIR>"
  else
    mv="no $MEM on this host: no MemVID to carry, skip the 26 leg"
  fi
  echo "kc-export: $n file(s); $mv"
  echo "copy $OUT to the v0.4 host like a credential store, delete it after §3.5"
  ;;
thaw)
  [ "${3:-}" = --rehearsal ] || { echo "a rollback leaves v0.5 frozen (runbook §3.8); thaw is for rehearsals: add --rehearsal" >&2; exit 1; }
  code=$(maint disable -X POST -o /dev/null -w '%{http_code}')
  echo "maintenance disable: HTTP $code; status: $(maint status)"
  if [ -f "$STATE" ]; then
    for c in $(sort -u "$STATE"); do docker start "$c" >/dev/null && echo "started ingress: $c"; done
    rm -f "$STATE"
  fi
  ;;
*) echo "unknown mode: $MODE (freeze|export|thaw)" >&2; exit 1 ;;
esac
