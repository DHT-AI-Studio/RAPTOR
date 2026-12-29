# Runbook: migrating users across hosts

Step-by-step commands for running this tool from a v0.4 host into a v0.5 host on another machine, for a pilot
(`--users`) or the real migration. It follows a real pilot of one user, with every host,
address, id and path replaced by a variable. [README.md](../README.md) gives the overall procedure;
this file is how to carry it out when the two hosts are separate machines.

No store is written before step 9 (accounts, databases, files) and step 14 (MemVID); v0.4 is only ever read.
Every write is preceded by a dry run of the same step, and step 7 shows what v0.5 already holds before anything
is written.

## How it is wired

- The tool runs on the **v0.4 host** in a container with `--network host`. v0.4's stores are reached at their
  container IPs (step 4 resolves them), v0.5's over the LAN.
- v0.5's PostgreSQL and Redis are usually not published: a **forward SSH tunnel** from the v0.4 host serves them
  on its loopback (step 3).
- MemVID needs both volumes local to the tool (DETAILS.md, MemVID: the target checks read the target directory).
  So the **source** user directories are copied to the v0.5 host and the MemVID step runs **there**, with v0.5's
  real volume mounted. v0.4's PostgreSQL and Redis reach it through a **reverse SSH tunnel** (steps 10-14).
  Never point `DST_MEMVID_ROOT` at a copy or a staging directory: the checks would pass against it.
- The temporal backfill runs in v0.5's Module 25 container (step 15).

## Before you start

- An approved mapping (README, Mapping).
- Decide, by looking at v0.5 (steps 7 and 11 show it):
  - lakeFS repository on v0.5 empty (bare): `--restore-refs`; already in use: `--graft-refs`.
  - A target MemVID user directory that already holds files: stop and decide. `--memvid-overwrite-existing`
    moves them aside (nothing is deleted); without it the user stops.
  - A v0.5 Keycloak account with the same id and username (realm-import seed users): `--keycloak-overwrite-existing`.
- One operator runs every command on the hosts; results go into an operation log kept outside the repo.
- No value of a secret is ever printed: the commands below read them into files (mode 600) or variables.

## 0. Variables

Write them once on the v0.4 host, then copy the file to the v0.5 host. No secrets in it.

```bash
mkdir -m 700 -p ~/migration-work && cd ~/migration-work
cat > vars.sh <<'EOF'
# Cross-host migration -- no secrets in this file
SRC_HOST=<v0.4 host address>
DST_HOST=<v0.5 host address>
DST_SSH=<ssh user>@$DST_HOST
WORK=~/migration-work                       # on both hosts, mode 700
COMMIT=<commit of the tool to run>
TAG=raptor/data-migration:$COMMIT           # the image, built on each host (step 1, step 11)
USERS="<v0.4 sub> ..."                      # --users (a pilot); empty for the real migration
TARGETS="<v0.5 sub> ..."                    # their targets from the mapping, in the same order
REALM=dhtsolution

# v0.4 (source)
SRC_ENV=<path of the v0.4 env file with the SRC_* settings>
SRC_NET=<v0.4 docker network>
SRC_STORES="raptor-arcadedb raptor-postgres raptor-redis-standalone lakefs seaweedfs-s3"   # names in SRC_ENV
SRC_PG=<v0.4 PostgreSQL container>   SRC_REDIS=<v0.4 Redis container>
SRC_KC_DB=<v0.4 Keycloak database container>   SRC_KC_IMAGE=<image of the v0.4 Keycloak container>
SRC_MEMVID_VOL=<v0.4 MemVID volume>         # docker volume ls

# v0.5 (target)
DST_PG=<container>  DST_REDIS=<container>  DST_ARCADEDB=<container>  DST_KEYCLOAK=<container>
DST_LAKEFS=<container>  DST_S3=<container>  DST_M25=<personal-db-service container>  DST_M26=<memory-service container>
DST_LAKEFS_PORT=8000                        # check: another service may hold 8000
DST_LAKEFS_REPOSITORY=asset-management
DST_MEMVID_VOL=<v0.5 MemVID volume>
DST_FRONTEND=http://$DST_HOST:<demo frontend port>   # step 16
EOF
chmod 600 vars.sh && . ./vars.sh
ssh $DST_SSH 'mkdir -m 700 -p ~/migration-work' && scp vars.sh $DST_SSH:migration-work/
```

Container names: `sudo docker ps --format '{{.Names}}\t{{.Ports}}'` on each host, which also shows what is
published; ArcadeDB 2480, Module 25 8025, Keycloak 8080, S3 8333 by default, lakeFS as found.

## 1. Work dir, mapping, tool image (v0.4 host)

```bash
cd $WORK && . ./vars.sh
mkdir -m 700 -p reports
install -m 600 <approved mapping.csv> mapping.csv
for u in $USERS; do grep -c "^$u," mapping.csv; done        # 1 each
git -C <repo checkout> log --oneline -1 "$COMMIT"
git -C <repo checkout> archive --format=tar.gz -o "$WORK/tool-$COMMIT.tgz" "$COMMIT":deployment/tools/data-migration
mkdir tool && tar -C tool -xzf "tool-$COMMIT.tgz"
(umask 022; chmod -R a+rX tool) && sudo docker build -t "$TAG" tool 2>&1 | tail -3
```

The image runs as `nobody`: sources must be world-readable (`chmod -R a+rX`), or it fails at start with
`PermissionError` on `/service/app/__init__.py`.

## 2. v0.5's credentials into `dst.env`

On the **v0.5 host**, from the running containers (values never shown). The names inside the containers are
v0.5's; check them with `docker inspect` if a deployment differs. Module `.env` files may hold placeholders only.

```bash
. ~/migration-work/vars.sh
sudo -v
umask 077
e() { sudo docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" | sed -n "s/^$2=//p"; }
cat > ~/dst.env <<EOF
# v0.5 target -- from the running containers; keep mode 600, never commit
DST_ARCADEDB_URL=http://$DST_HOST:2480
DST_ARCADEDB_USER=root
DST_ARCADEDB_PASSWORD=$(e $DST_ARCADEDB ARCADEDB_ROOT_PASSWORD)
DST_PERSONAL_DB_URL=http://$DST_HOST:8025
DST_PG_HOST=127.0.0.1
DST_PG_PORT=25432
DST_PG_USER=$(e $DST_PG POSTGRES_USER)
DST_PG_PASSWORD=$(e $DST_PG POSTGRES_PASSWORD)
DST_REDIS_URL=redis://:$(e $DST_REDIS REDIS_PASSWORD)@127.0.0.1:26379/0
DST_KEYCLOAK_URL=http://$DST_HOST:8080
DST_KEYCLOAK_REALM=$REALM
DST_KEYCLOAK_ADMIN_USER=$(e $DST_KEYCLOAK PERMANENT_MASTER_ADMIN_USER)
DST_KEYCLOAK_ADMIN_PASSWORD=$(e $DST_KEYCLOAK PERMANENT_ADMIN_PASSWORD)
DST_LAKEFS_URL=http://$DST_HOST:$DST_LAKEFS_PORT
DST_LAKEFS_ACCESS_KEY=$(e $DST_LAKEFS LAKECTL_CREDENTIALS_ACCESS_KEY_ID)
DST_LAKEFS_SECRET_KEY=$(e $DST_LAKEFS LAKECTL_CREDENTIALS_SECRET_ACCESS_KEY)
DST_LAKEFS_REPOSITORY=$DST_LAKEFS_REPOSITORY
DST_S3_URL=http://$DST_HOST:8333
DST_S3_ACCESS_KEY=$(e $DST_S3 AWS_ACCESS_KEY_ID)
DST_S3_SECRET_KEY=$(e $DST_S3 AWS_SECRET_ACCESS_KEY)
DST_MEMVID_ROOT=/memvid-dst
EOF
grep -cE '=$|:@' ~/dst.env     # 0 = no empty value
cip() { sudo docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$1"; }
printf 'DST_PG_IP=%s\nDST_REDIS_IP=%s\n' "$(cip $DST_PG)" "$(cip $DST_REDIS)" > ~/dst-ips.sh   # no secret
cat ~/dst-ips.sh
umask 022
```

The container IPs are read here, on the v0.5 host, because `sudo` over `ssh` has no terminal to ask for a
password. They change when a container is recreated: write the file again then.

Keycloak: use the permanent master admin, not the bootstrap `admin`, which a password rotator may change.

Then on the **v0.4 host**, fetch it and remove the v0.5 copy:

```bash
cd $WORK && . ./vars.sh
scp $DST_SSH:dst.env dst.env && scp $DST_SSH:dst-ips.sh dst-ips.sh
ssh $DST_SSH 'rm ~/dst.env ~/dst-ips.sh && echo removed'
chmod 600 dst.env dst-ips.sh
grep -v '^#' dst.env | cut -d= -f1 | tr '\n' ' '; echo       # key names only
```

## 3. Forward tunnel and connection checks (v0.4 host)

```bash
cd $WORK && . ./vars.sh && . ./dst-ips.sh
ssh -f -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:25432:$DST_PG_IP:5432 -L 127.0.0.1:26379:$DST_REDIS_IP:6379 $DST_SSH
pgrep -af "25432:$DST_PG_IP"

set -a && . ./dst.env && set +a
sudo docker run --rm --network host -e PGPASSWORD="$DST_PG_PASSWORD" postgres:15 \
  psql -h 127.0.0.1 -p 25432 -U "$DST_PG_USER" -d postgres -tAc 'select 1'
RP=$(sed -E 's#^redis://:([^@]*)@.*#\1#' <<<"$DST_REDIS_URL")
sudo docker run --rm --network host redis:7.4-alpine redis-cli --no-auth-warning -h 127.0.0.1 -p 26379 -a "$RP" ping
unset RP
curl -s -o /dev/null -w 'arcadedb %{http_code}\n' -u "root:$DST_ARCADEDB_PASSWORD" $DST_ARCADEDB_URL/api/v1/server
curl -s -o /dev/null -w 'keycloak %{http_code}\n' -d grant_type=password -d client_id=admin-cli \
  --data-urlencode "username=$DST_KEYCLOAK_ADMIN_USER" --data-urlencode "password=$DST_KEYCLOAK_ADMIN_PASSWORD" \
  $DST_KEYCLOAK_URL/realms/master/protocol/openid-connect/token
curl -s -o /dev/null -w 'lakefs %{http_code}\n' -u "$DST_LAKEFS_ACCESS_KEY:$DST_LAKEFS_SECRET_KEY" \
  $DST_LAKEFS_URL/api/v1/repositories
```

Expected: `1`, `PONG`, and `200` three times. A lakeFS 404 usually means the wrong port.
Test Redis with `redis-cli -a`: `-u redis://:pw@...` sends an empty user name and gets `WRONGPASS` (the tool,
redis-py, does not).

## 4. Full env file: `make-env.sh` (v0.4 host)

`SRC_ENV` names v0.4's stores by container name or network alias, which `--network host` cannot resolve. This
swaps each for its container IP and appends `dst.env`. Container IPs change when a container is recreated:
run it again before each session.

```bash
cd $WORK && cat > make-env.sh <<'EOF'
#!/usr/bin/env bash
# migration.env = SRC_ENV with v0.4 container names / aliases replaced by their IPs, plus dst.env
set -euo pipefail
cd "$(dirname "$0")" && . ./vars.sh
[ -s dst.env ] || { echo "write dst.env first"; exit 1; }
table=$(sudo docker inspect -f '{{.Name}}{{range .NetworkSettings.Networks}} {{.IPAddress}}|{{join .Aliases ","}}{{end}}' $(sudo docker ps -q))
ip_of() { awk -v n="$1" '{ if ($1=="/"n) { split($2,a,"|"); print a[1]; exit }
  for (i=2;i<=NF;i++) { split($i,a,"|"); if (index(","a[2]",", ","n",")) { print a[1]; exit } } }' <<<"$table"; }
sed_args=()
for c in $SRC_STORES; do
  ip=$(ip_of "$c"); [ -n "$ip" ] || { echo "no container or alias $c"; exit 1; }
  echo "$c -> $ip"
  sed_args+=(-e "s#([@/=])$c([:/]|\$)#\\1$ip\\2#")
done
umask 077
{ grep -E '^SRC_' "$SRC_ENV" | grep -v '^SRC_MEMVID_ROOT=' | sed -E "${sed_args[@]}"
  echo "SRC_MEMVID_ROOT=/memvid-src"
  cat dst.env; } > migration.env
grep -v '^#' migration.env | cut -d= -f1 | tr '\n' ' '; echo
EOF
chmod 700 make-env.sh && ./make-env.sh
```

## 5. Keycloak export (v0.4 host)

A one-shot container of v0.4's Keycloak image against its database. Never `kc.sh export` inside the running
Keycloak (DETAILS.md, Exporting v0.4's accounts). In the real migration, export during the login freeze.

```bash
cd $WORK && . ./vars.sh
KCDB_PW=$(sudo docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $SRC_KC_DB | sed -n 's/^POSTGRES_PASSWORD=//p')
KC_URL=jdbc:postgresql://$SRC_KC_DB:5432/keycloak  # trufflehog:ignore
mkdir -m 700 kc-export && chmod 777 kc-export
sudo docker run --rm --pull=never --network $SRC_NET \
  -e KC_DB=postgres -e KC_DB_URL=$KC_URL \
  -e KC_DB_USERNAME=keycloak -e KC_DB_PASSWORD="$KCDB_PW" \
  -v "$PWD/kc-export:/export" $SRC_KC_IMAGE \
  export --dir /export --realm $REALM --users different_files 2>&1 | tail -4
unset KCDB_PW
sudo chown -R "$(id -u):$(id -g)" kc-export && chmod 700 kc-export && chmod 600 kc-export/*
ls kc-export
```

"Changes detected in configuration. Updating the server image" concerns the one-shot container only. The export
holds every account's password hash: delete it at the end (step 17).

## 6. Dry run: keycloak, personal_db, postgres, objects (v0.4 host)

Writes nothing. Use `--restore-refs` instead of `--graft-refs` for a bare v0.5 repository; drop
`--keycloak-overwrite-existing` if it was not decided.

```bash
cd $WORK && . ./vars.sh
sudo docker run --rm --network host --user "$(id -u):$(id -g)" --env-file migration.env \
  -v "$PWD/kc-export:/work/kc-export:ro" -v "$PWD/mapping.csv:/work/mapping.csv:ro" -v "$PWD/reports:/work/reports" \
  $TAG run --mapping /work/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} \
  --stores keycloak personal_db postgres objects \
  --keycloak-export /work/kc-export --keycloak-overwrite-existing --graft-refs --dry-run
echo "exit=$?"
```

Check in the report (README, Procedure step 4): `unresolved_databases` empty (a pilot lists the other mapped
users under `outside_run_databases`, which is not a failure), Keycloak `overwritten` only where decided, no
conflicts, the `refs` plan. The objects step reads the whole source repository and history: minutes.

## 7. MemVID: look at v0.5's volume (v0.5 host, read-only)

```bash
. ~/migration-work/vars.sh
sudo docker inspect $DST_M26 -f 'user={{.Config.User}} {{range .Mounts}}{{.Name}}:{{.Destination}} {{end}}'
MP=$(sudo docker volume inspect $DST_MEMVID_VOL -f '{{.Mountpoint}}'); echo "$MP"
sudo stat -c '%u:%g %a %n' "$MP"
for t in $TARGETS; do sudo find "$MP/user_$t" -type f ! -name '*.lock' -printf '%u:%g %m %s %TY-%Tm-%Td %TH:%TM %P\n' 2>&1; done
```

The root is `root` and 777 by design; user directories belong to Module 26 (uid 10026), mode 700. A target user
directory that already holds files is a decision (see Before you start). Also look at its Redis index:

```bash
R() { sudo docker exec -i $DST_REDIS sh -c 'redis-cli --no-auth-warning -a "$REDIS_PASSWORD" "$@"' _ "$@"; }
for t in $TARGETS; do R zrange "memory:sessions:$t" 0 -1 withscores; done
```

## 8. Monitor (optional, v0.4 host)

The tool logs nothing during the file copy. To watch it, count the outbound bytes of the interface that routes to
v0.5, starting **with** the run (a baseline taken later misses what was already sent):

```bash
IF=$(ip route get $DST_HOST | grep -o 'dev [^ ]*' | cut -d' ' -f2)
P=$(awk -v i="$IF:" '$1==i{print $10}' /proc/net/dev); B0=$P
while sleep 10; do B=$(awk -v i="$IF:" '$1==i{print $10}' /proc/net/dev)
  awk -v b="$B" -v p="$P" -v b0="$B0" -v t="$(date +%T)" 'BEGIN{printf "%s %6.1f MB/s  %5.1f GB since start\n", t, (b-p)/10e6, (b-b0)/1e9}'
  P=$B; done
```

It counts the whole host's traffic. The report's `bytes_copied` is the authority.

## 9. Run: keycloak, personal_db, postgres, objects (v0.4 host -> writes to v0.5)

The same command as step 6 without `--dry-run`. v0.5 gains the accounts, the users' databases, their rows (plus
`raptor_migration.ledger`), their objects and `_lakefs/` metadata only where missing, and the history
(`--graft-refs`: commits under their own ids and one branch per user; nothing else in the repository changes).

```bash
cd $WORK && . ./vars.sh
sudo docker run --rm --network host --user "$(id -u):$(id -g)" --env-file migration.env \
  -v "$PWD/kc-export:/work/kc-export:ro" -v "$PWD/mapping.csv:/work/mapping.csv:ro" -v "$PWD/reports:/work/reports" \
  $TAG run --mapping /work/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} \
  --stores keycloak personal_db postgres objects \
  --keycloak-export /work/kc-export --keycloak-overwrite-existing --graft-refs
echo "exit=$?"
```

Expected: `ok: true`, every store `done`, refs `grafted` (or restored).

## 10. Reconcile: keycloak, personal_db, postgres, objects (v0.4 host, read-only)

```bash
cd $WORK && . ./vars.sh
sudo docker run --rm --network host --user "$(id -u):$(id -g)" --env-file migration.env \
  -v "$PWD/kc-export:/work/kc-export:ro" -v "$PWD/mapping.csv:/work/mapping.csv:ro" -v "$PWD/reports:/work/reports" \
  $TAG reconcile --mapping /work/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} \
  --stores keycloak personal_db postgres objects --keycloak-export /work/kc-export
echo "exit=$?"
```

Expected: `exit=0`, every store `match: true`; objects `not_readable_through_lakefs 0` (every file reads through
v0.5's lakeFS at its v0.4 version id) and `unexpected_in_target 0`.

## 11. MemVID: tool image and source copy on the v0.5 host

The v0.5 host may be another architecture (e.g. aarch64): build the image there, from the same commit.

On the **v0.4 host**:

```bash
cd $WORK && . ./vars.sh
SRC_MP=$(sudo docker volume inspect $SRC_MEMVID_VOL -f '{{.Mountpoint}}')
sudo tar -C "$SRC_MP" --numeric-owner -cpzf memvid-src.tgz $(for u in $USERS; do echo user_$u; done)
sudo chown "$(id -u):$(id -g)" memvid-src.tgz && chmod 600 memvid-src.tgz
sha256sum memvid-src.tgz "tool-$COMMIT.tgz"
scp mapping.csv memvid-src.tgz "tool-$COMMIT.tgz" $DST_SSH:migration-work/
```

`tar -p --numeric-owner` keeps owners and mtimes: mtimes drive the retention check. A full migration copies every
`user_*` directory the mapping names. The copy is only read; the source stays untouched.

On the **v0.5 host**:

```bash
cd ~/migration-work && . ./vars.sh && umask 022
sha256sum memvid-src.tgz "tool-$COMMIT.tgz"                 # the same as on the v0.4 host
chmod 600 vars.sh mapping.csv
sudo install -d -o 10026 -g 10026 -m 700 /var/tmp/memvid-src
sudo tar -C /var/tmp/memvid-src --numeric-owner -xpzf memvid-src.tgz && rm memvid-src.tgz
sudo find /var/tmp/memvid-src -type f ! -name '*.lock' | wc -l
mkdir tool && tar -C tool -xzf "tool-$COMMIT.tgz" && rm "tool-$COMMIT.tgz"
ls -l tool/app/__init__.py                                     # -rw-r--r--
sudo docker build -t "$TAG" tool 2>&1 | tail -3
sudo docker run --rm "$TAG" run --help | grep -c memvid-overwrite-existing   # 2: this tool
```

A `umask 077` left in the shell makes the sources unreadable to `nobody` (step 1): `chmod -R a+rX tool` and rebuild.

## 12. MemVID: reverse tunnel and env file

On the v0.5 host the tool reads v0.4's PostgreSQL (GDPR state, retention policy) and Redis (session index)
through a reverse tunnel from the v0.4 host, and writes v0.5's Redis at its container IP (host network).

On the **v0.4 host**:

```bash
cd $WORK && . ./vars.sh && . ./dst-ips.sh
SRC_PG_IP=$(sudo docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $SRC_PG)
SRC_REDIS_IP=$(sudo docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $SRC_REDIS)
ssh -f -N -o ExitOnForwardFailure=yes \
  -R 127.0.0.1:35432:$SRC_PG_IP:5432 -R 127.0.0.1:36379:$SRC_REDIS_IP:6379 $DST_SSH
pgrep -af "35432:$SRC_PG_IP"
( umask 077
  { echo "# MemVID step, run on the v0.5 host -- source via the reverse tunnel; mode 600, never commit"
    echo "SRC_PG_HOST=127.0.0.1"
    echo "SRC_PG_PORT=35432"
    grep -E '^SRC_PG_(USER|PASSWORD)=' "$SRC_ENV"
    grep '^SRC_REDIS_URL=' "$SRC_ENV" | sed -E 's#@[^@/]+(/[0-9]+)?$#@127.0.0.1:36379\1#'
    echo "SRC_MEMVID_ROOT=/memvid-src"
    echo "DST_MEMVID_ROOT=/memvid-dst"
    grep '^DST_REDIS_URL=' dst.env | sed "s#@127.0.0.1:26379/#@$DST_REDIS_IP:6379/#"
  } > memvid.env )
grep -v '^#' memvid.env | sed -E 's#(PASSWORD=).*#\1***#; s#(redis://)[^@]*@#\1***@#'
scp memvid.env $DST_SSH:migration-work/
```

## 13. MemVID: checks and dry run (v0.5 host)

The target volume is mounted **read-only**. Add `--memvid-overwrite-existing` only if it was decided (step 7).

```bash
cd ~/migration-work && . ./vars.sh && chmod 600 memvid.env
ss -ltn | grep -E '127.0.0.1:(35432|36379)'
set -a && . ./memvid.env && set +a
sudo docker run --rm --network host -e PGPASSWORD="$SRC_PG_PASSWORD" postgres:15 \
  psql -h 127.0.0.1 -p 35432 -U "$SRC_PG_USER" -d privacy_compliance -tAc 'select 1'
for u in "$SRC_REDIS_URL" "$DST_REDIS_URL"; do
  sudo docker run --rm --network host redis:7.4-alpine redis-cli --no-auth-warning \
    -h "$(sed -E 's#.*@([^:]+):.*#\1#' <<<"$u")" -p "$(sed -E 's#.*:([0-9]+)/.*#\1#' <<<"$u")" \
    -a "$(sed -E 's#^redis://:?([^@]*)@.*#\1#' <<<"$u")" ping
done

sudo install -d -o 10026 -g 10026 -m 700 reports-memvid
sudo install -o 10026 -g 10026 -m 600 mapping.csv reports-memvid/mapping.csv
sudo docker run --rm --network host --user 10026:10026 --env-file memvid.env \
  -v /var/tmp/memvid-src:/memvid-src:ro -v $DST_MEMVID_VOL:/memvid-dst:ro -v "$PWD/reports-memvid:/work/reports" \
  $TAG run --mapping /work/reports/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} \
  --stores memvid --dry-run --memvid-overwrite-existing
echo "exit=$?"
```

Expected: `1`, `PONG` twice, then `dry_run` per user with the planned files and sessions; with the option,
`replaced_files` / `replaced_sessions` equal what step 7 showed. Without it, a target directory holding files
stops with `the target directory already holds files this migration did not write`: the check works.

## 14. MemVID: run and reconcile (v0.5 host)

No one logged in as the migrated users meanwhile. The volume is read-write for the run only.

```bash
cd ~/migration-work && . ./vars.sh
sudo docker run --rm --network host --user 10026:10026 --env-file memvid.env \
  -v /var/tmp/memvid-src:/memvid-src:ro -v $DST_MEMVID_VOL:/memvid-dst -v "$PWD/reports-memvid:/work/reports" \
  $TAG run --mapping /work/reports/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} \
  --stores memvid --memvid-overwrite-existing
echo "exit=$?"
sudo docker run --rm --network host --user 10026:10026 --env-file memvid.env \
  -v /var/tmp/memvid-src:/memvid-src:ro -v $DST_MEMVID_VOL:/memvid-dst:ro -v "$PWD/reports-memvid:/work/reports" \
  $TAG reconcile --mapping /work/reports/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} \
  --stores memvid
echo "exit=$?"
```

Expected: run `done`, `migrated` = planned files, no conflicts; reconcile `match: true`. What was moved aside
is in `<volume>/.migration-replaced/user_<target>-<run_id>/` with `redis-index-<run_id>.json`; to undo, move the
files back and recreate the index entries from the JSON. Check what was moved (sizes, modes and mtimes as in
step 7, directories 10026 mode 700):

```bash
MP=$(sudo docker volume inspect $DST_MEMVID_VOL -f '{{.Mountpoint}}')
sudo find "$MP/.migration-replaced" -printf '%u:%g %m %s %TY-%Tm-%Td %TH:%TM %P\n' 2>/dev/null || echo "nothing moved"
```

Then confirm the index took v0.4's values:

```bash
R() { sudo docker exec -i $DST_REDIS sh -c 'redis-cli --no-auth-warning -a "$REDIS_PASSWORD" "$@"' _ "$@"; }
for t in $TARGETS; do R zcard "memory:sessions:$t"; R get "memory:session:$t:default:turn_count"; done
```

A reconcile run later can report a session file as `changed`: the user has chatted on v0.5 since. That is v0.5's
own data, and a `--resync` reports it as a conflict and leaves it.

## 15. Temporal backfill, then reconcile personal_db

v0.4 has no date normalisation, so the migrated `TemporalFact` rows still hold the extractor's date strings
(DETAILS.md, Temporal facts). On a v0.5 host other users already use, backfill only the migrated users
(`--branch`); `--all` rewrites every user's database.

On the **v0.5 host**:

```bash
. ~/migration-work/vars.sh
for t in $TARGETS; do
  sudo docker exec $DST_M25 python -m app.services.temporal_backfill --branch "$t" --dry-run 2>&1 | grep '\[backfill\]'
done
for t in $TARGETS; do
  sudo docker exec $DST_M25 python -m app.services.temporal_backfill --branch "$t" 2>&1 | grep '\[backfill\]'
  echo "exit=${PIPESTATUS[0]}"
done
```

Even `--dry-run` first runs Module 25's `initialize_schema` (`CREATE ... IF NOT EXISTS` only: types, properties,
indexes, no data). Expected: `pending_after` 0, `errors` []; `quarantined` rows are kept with unknown dates.

On the **v0.4 host**:

```bash
cd $WORK && . ./vars.sh
sudo docker run --rm --network host --user "$(id -u):$(id -g)" --env-file migration.env \
  -v "$PWD/mapping.csv:/work/mapping.csv:ro" -v "$PWD/reports:/work/reports" \
  $TAG reconcile --mapping /work/mapping.csv --report-dir /work/reports ${USERS:+--users $USERS} --stores personal_db
echo "exit=$?"
```

Expected: `match: true` (a `TemporalFact` is compared by its original dates).

## 16. Check as the user

Through the gateway, with the user's own v0.4 password, read-only ([check_as_user.py](../check_as_user.py), part of
the commit extracted in step 1). On the **v0.4 host**:

```bash
cd $WORK/tool && . ../vars.sh
python3 check_as_user.py $DST_FRONTEND <username> "<a word from the user's videos>"; echo "exit=$?"
```

| Check | Gateway path | Proves |
|---|---|---|
| login | `/sso/login` | the Keycloak account and its password |
| upload history | `/asset/users/commits` | `commit_history` |
| download link + first KB | `/asset/filedownload/{path}/{v0.4 version id}` | objects and the lakeFS history |
| thumbnail | `/asset/thumbnail` (active assets only) | objects |
| faces of a video | `/identity/file/{version}/pending-persons` | the face layer |
| people | `/identity/identities` | `Identity` |
| video search | `/search/video_search` | chunks and embeddings |
| memory timeline | `/memory/timeline` | MemVID through the gateway |

The keyword must be a real word from the user's content; a placeholder finds nothing. The gateway lists no
MemVID sessions, so on the **v0.5 host** ask Module 26 itself (ids and turn counts only, no text):

```bash
. ~/migration-work/vars.sh
for t in $TARGETS; do sudo docker exec $DST_M26 python -c '
import json, sys, urllib.request as u
U = sys.argv[1]
get = lambda p: json.load(u.urlopen(u.Request("http://localhost:8026" + p, headers={"X-User-ID": U})))
s = get("/memory/sessions"); print(len(s), "sessions")
for x in sorted(s, key=lambda x: x["session_id"]): print(x["session_id"], x["turn_count"])
print("default: recent turns readable:", len(get("/memory/sessions/default/recent?n=3")))' "$t"; done
```

The last line proves Module 26 can open the files the tool wrote.

## 17. Clean up

On the **v0.4 host**:

```bash
cd $WORK && . ./vars.sh
pkill -f "25432:" ; pkill -f "35432:"            # the forward and reverse tunnels (check pgrep -af first)
pgrep -af 'ssh -f -N' || echo "no tunnel"
rm -rf kc-export                                # every account's password hash
shred -u dst.env migration.env memvid.env 2>/dev/null || rm -f dst.env migration.env memvid.env
```

On the **v0.5 host**:

```bash
sudo rm -rf /var/tmp/memvid-src                 # v0.4's MemVID copy (personal data)
shred -u ~/migration-work/memvid.env
```

Keep the reports (they hold real user ids: with the operator, not in git) and the operation log. Keep
`.migration-replaced/` until the users have accepted the result, then delete it. Rotate any credential that was
shown or pasted during the run.

## Pitfalls seen in the pilot

- **MemVID into a staging directory**: the target checks ran against the empty stand-in and passed, while the
  real target already held sessions of the same names. Copy the source to v0.5 instead (steps 11-14).
- **lakeFS port**: v0.5's lakeFS was not on 8000 (another service was); a 404 from the API means the wrong port.
- **`redis-cli -u redis://:pw@`** sends an empty user name: `WRONGPASS`. Use `-a`.
- **umask 077** in the shell made the image unreadable to `nobody`: `PermissionError` at start.
- **Container names in `SRC_ENV`** do not resolve with `--network host`: `make-env.sh`, re-run after a restart.
- **Bandwidth monitor** started late showed 12 of 27.7 GB: start it with the run; trust `bytes_copied`.
- **Thumbnail 409**: the asset was not `active`. Pick active videos when checking by hand.
- **A session `changed` after the run**: the user chatted on v0.5. Expected, and never overwritten.
