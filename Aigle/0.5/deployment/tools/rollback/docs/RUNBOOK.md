# Rollback runbook — v0.5 → v0.4

The procedure for falling back from a candidate v0.5 to v0.4-compatible operation when the v0.5
cutover fails.

> Written for v0.5 → v0.4. Rehearse it (§8) before relying on it, and treat it as the template for
> the next release's rollback (§10). Companion to [REVERSIBILITY.md](REVERSIBILITY.md) (what can be
> undone), [restore-verify](../../restore-verify/README.md) (the backup side) and the
> [data-migration tool](../../data-migration/README.md) (the forward move). The
> [rollback tool](../README.md) carries out the data step (§3.4).

---

## 1. The model: switch traffic back, carry v0.5's writes with it

`inventory.yaml` is explicit that a migrated store's *"v0.4 copy stays **read-only until the
migration is accepted**."* So during the candidate phase **v0.4 is still alive and intact**, and
falling back is first a **traffic** move: stop v0.5 taking requests, point the boundary at v0.4.

What v0.4 does not have is whatever v0.5 accepted after cutover. That is the **data** move: the
rollback tool reverses v0.5's mapped data into the live v0.4 (§3.4). Because v0.4 took no writes
while it was read-only, there is nothing on the v0.4 side to merge against — the tool UPSERTs
v0.5's state over v0.4's, store by store, and verifies what landed.

Two rules follow:

- **v0.4 stays closed until the data step is verified.** Opened earlier, a v0.4 write could be
  overwritten by the tool's UPSERT of the same key.
- **The rollback window is the candidate phase.** Once the migration is accepted and its
  bookkeeping dropped (matrix §3), migrated rows can no longer be told from v0.5-native ones;
  after the v0.4 host is decommissioned, the tool provisions a fresh v0.4 instead (§4), which is
  a longer outage, not a different procedure.

---

## 2. When to roll back, and which branch

Agree the trigger thresholds with the service owners before the cutover. The branch depends on how much
v0.5 has written and whether v0.4 is still trustworthy:

| Situation | Branch | Data step (§3.4) |
|---|---|---|
| v0.5 fails **early**: no v0.5 writes worth keeping | clean switch-back | skipped |
| v0.5 fails **late**: it has accepted writes users expect to keep | switch-back **with** data | rollback tool, `all` |
| v0.4's **own** store is compromised (shared NFS, a lost disk) | disaster (§7) | rebuild an empty v0.4, rollback tool `all` provisions it from v0.5 |

"Worth keeping" is a business call recorded with the decision; when unsure, run the data step —
its cost is downtime, skipping it costs every write v0.5 took.

---

## 3. Procedure

Every host, address and path is a variable; nothing is destructive until the step that says so.
Timestamp each step: the window from §3.1 to §3.7 is the rollback's measured outage.

### 3.1 Close v0.5's ingress

Point the front proxy / DNS for the public gateway at a maintenance response (or stop the v0.5
gateway's published port). Refuse, don't queue: a queued request replayed into v0.4 later would
skip the data step's GDPR and mapping rules. This is what stops the writes the write-freeze does
not cover — module 13's freeze is scoped to `/asset` and `/memory`, so chat (15), personal-index
(25), privacy (33) and Keycloak sign-ups only stop here.

### 3.2 Drain in-flight work

Let jobs already accepted finish *into v0.5*, where the data step will pick them up: wait until
the processing consumer groups' `kafka_consumergroup_lag` (Prometheus, module 14's exporter)
reaches 0 and stays there. A job that cannot finish is recorded (asset, version) and left for the
user to re-submit on v0.4 — it is not carried across half-done.

### 3.3 Freeze v0.5's writes

On the v0.5 host:

```bash
INGRESS_CONTAINERS="<§3.1 containers to stop, if any>" FREEZE_TTL=3600 \
  bash deployment/tools/rollback/scripts/v05-freeze-export.sh freeze <v0.5 deployment/modules/.env>
```

It closes the ingress containers named (§3.1), calls the gateway's
`POST /admin/maintenance/enable?ttl_seconds=<FREEZE_TTL>`, prints the freeze time and the
status, and the Kafka lag (§3.2) from Prometheus. The token is `.env`'s
`NFS_BACKUP_GATEWAY_INTERNAL_TOKEN` -- module 13's compose hands it to the gateway as
`GATEWAY_INTERNAL_ADMIN_TOKEN`. `.env`'s own `GATEWAY_INTERNAL_ADMIN_TOKEN` line is a `${...}`
reference only compose expands (or empty): sent as it stands, it answers 401. Run `freeze` again
to renew.

The same freeze `build.py --backup` uses; 04 and 26 enforce the shared Redis flag themselves, so
it reaches their Kafka workers and the services that call them directly. It needs
`GATEWAY_MAINTENANCE_ENABLED=true` on the v0.5 gateway. The TTL (default 600 s) is a crash
safety net, not the window: **renew it** (call `enable` again) until §3.4 has finished reading
v0.5, or set it longer than the data step's measured run. Record the freeze time — it is the
rollback's cut point: v0.5 writes after it are not carried.

### 3.4 Data step (late branch only)

The tool reads the **live** v0.5 stores, which is why it runs only after §3.1–3.3.

Before it runs:

- **Export the v0.5 realm and its MemVID tree** — the Admin API cannot read password hashes, so
  accounts are replayed from a `kc.sh` export (realm name = `DST_KEYCLOAK_REALM`); the 26 leg
  reads v0.5's MemVID files from a directory on the v0.4 host. On the v0.5 host:

  ```bash
  bash deployment/tools/rollback/scripts/v05-freeze-export.sh export <v0.5 .env> ./v05-export
  ```

  It writes `v05-export/kc-export/` and `v05-export/memvid.tar` (mode 700 / 600, the operator's,
  also when it fails part-way). Copy the directory to the v0.4 host and unpack `memvid.tar` there as root
  (`sudo tar --numeric-owner -xf memvid.tar -C <dir>`): that keeps the files' uid 10026, which the 26 leg runs
  as; a plain user's `tar` makes them the operator's and unreadable to it. That directory is
  `SRC_MEMVID_ROOT` (`SRC_MEMVID_DIR` for `run-26-in-container.sh`); pass `v05-export/kc-export`
  as `--keycloak-export`. Store it like a credential store and delete it after §3.5. By hand, the
  realm export is:

  A one-shot container of v0.5's Keycloak image against its database, as the forward runbook does.
  Never `kc.sh export` inside the running Keycloak: it rebuilds and persists that container's
  server configuration, and cannot open a dev-mode file database the server holds.

  ```bash
  KDB=raptor-keycloak-db-<v0.5 version>
  kenv() { docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$KDB" | sed -n "s/^$1=//p"; }
  KCDB_PW=$(kenv POSTGRES_PASSWORD)    # user and database too: KEYCLOAK_DB_USER may not be "keycloak"
  KC_URL="jdbc:postgresql://$KDB:5432/$(kenv POSTGRES_DB)"  # trufflehog:ignore
  mkdir -m 700 kc-export && chmod 777 kc-export
  docker run --rm --pull=never --network <v0.5 network> \
    -e KC_DB=postgres -e KC_DB_URL="$KC_URL" \
    -e KC_DB_USERNAME="$(kenv POSTGRES_USER)" -e KC_DB_PASSWORD="$KCDB_PW" \
    -v "$PWD/kc-export:/export" quay.io/keycloak/keycloak:26.6.2 \
    export --dir /export --realm <realm> --users different_files 2>&1 | tail -4
  unset KCDB_PW
  sudo chown -R "$(id -u):$(id -g)" kc-export && chmod 700 kc-export && chmod 600 kc-export/*
  ```

- **Let the v0.4 realm keep v0.5's attributes.** v0.5 accounts carry `gdpr_consent_*`; a v0.4
  realm whose user profile has `unmanagedAttributePolicy` unset drops them silently. In the v0.4
  admin console: *Realm settings → General → Unmanaged attributes → Admin can edit*
  (`ADMIN_EDIT`). The tool stops the 06 leg, naming the attributes, if this is not set.

The 26 leg writes as Module 26's uid 10026 and refuses any other; the export stays the
operator's (mode 700). So 26 runs on its own, after the rest, with a mapping copy and a report
directory that uid can read and write:

```bash
python rollback.py all -m 24,03,06,04 --dry-run --mapping <csv> --keycloak-export ./kc-export --i-am-on-an-isolated-host
sudo -u '#10026' --preserve-env python rollback.py replay -m 26 --dry-run --mapping <csv for 10026> \
    --report-dir <dir for 10026> --i-am-on-an-isolated-host
# both exit 0: the same two commands without --dry-run, in the same order
```

Where v0.4's MemVID is a docker volume (under `/var/lib/docker`, which uid 10026 cannot reach from
the host), run the 26 leg in a throwaway container as that uid instead of `sudo -u`:

```bash
ROLLBACK_ENV=<file exporting the SRC_* / DST_* / ROLLBACK_* variables> \
SRC_MEMVID_DIR=<v0.5 MemVID storage dir> DST_MEMVID_VOLUME=<v0.4 MemVID volume> \
WORK_DIR=<dir holding mapping.csv> \
sudo -E bash deployment/tools/rollback/scripts/run-26-in-container.sh --dry-run --i-am-on-an-isolated-host
# then without --dry-run
```

Its reports go to `WORK_DIR/reports-26`, owned by that uid (mode 700 / 600): read them as root.
The paths in them are the container's: `/dst` is `DST_MEMVID_VOLUME`, so act on the
`memvid-set-aside` list (§3.5b) in a container with that volume at `/dst`, e.g.
`docker run --rm -v <volume>:/dst -v <list>:/l:ro <image> sh -c 'xargs -r rm -f < /l'`.

**Before the 04 leg, on the v0.4 host (root).** Its SeaweedFS writes through that host's own 01
NFS (loopback). A sustained copy of tens of GB there can wedge every nfsd in memory reclaim, past
any later pause, so cap the dirty pages for the run. Stop v0.4's `raptor-seaweedfs-backup` as well
-- Module 04's filer replica, not a backup of the kind §7 says v0.4 lacks: it copies the whole filer
again on every start, doubling the writes through the same NFS. Its restart is such a copy too, so
the cap comes off only after it:

```bash
sudo bash deployment/tools/rollback/scripts/dirty-cap.sh on     # saves the four values, sets 64 MB / 256 MB
docker stop raptor-seaweedfs-backup
# ... the data step, §3.5 ...
docker start raptor-seaweedfs-backup
# once its re-copy is done (its log stops listing files: docker logs --since 5m raptor-seaweedfs-backup)
sudo bash deployment/tools/rollback/scripts/dirty-cap.sh off    # restores them
```

Run the tool on the v0.4 host too: its pressure guard reads this host's `/proc` (memory PSI, dirty
pages) and pauses the copy before the target wedges; past `ROLLBACK_GUARD_MAX_PAUSE` the leg fails
and a re-run copies only what is missing. `ROLLBACK_OBJECT_MBPS` caps the copy rate (e.g. `50`),
`ROLLBACK_OBJECT_CONCURRENCY` the files copied at once (default 4). Keep `ROLLBACK_GUARD_DIRTY_MB`
(default 192) under the `vm.dirty_bytes` set above, or the kernel throttles first and the guard
never sees the limit.

With no approved CSV (a v0.4 provisioned from this v0.5), the first command takes
`--identity-mapping` in place of `--mapping <csv>`, and the 26 command takes the
`<run_id>.identity-mapping.txt` it wrote, copied where uid 10026 can read it, as `--mapping`
(with `run-26-in-container.sh`: `MAPPING_FILE=<that file>`).

The dry run exits 1 on what the real run would fail on: Keycloak username / email conflicts, files
v0.5's lakeFS cannot serve, a v0.4 personal database missing with no `DST_PERSONAL_DB_URL`, the
MemVID uid / owner, and any selected store left unconfigured (the v0.4 side included: the dry run
reads it). Fix those before the real run.

**Between the two runs, clear withdrawn consents on v0.4.** A user who withdrew a purpose on
v0.5 had that purpose's store erased there; v0.4 still holds its pre-cutover copy, and the data
step only adds. The dry run writes `<run_id>.consent-withdrawals.txt` (mode 600; `v0.4 id<TAB>store`)
— every mapped user's withdrawal, finished on v0.5 or not, whatever the run decides for the user.
For each line, on the v0.4 host, before the real run (which then writes only v0.5's current
state back):

| store | clear on v0.4 |
|---|---|
| `module_26` (memory) | `curl -X DELETE -H "X-Internal-Token: $TOKEN" $V04_MEMORY/internal/gdpr/user/<id>` |
| `module_25` (face detection) | in the user's ArcadeDB database, `DELETE FROM` each of `IdentityHistory`, `Identity`, `FaceGroup`, `FaceTrace`, `Face` (edges go with them) — v0.4 has no face-layer endpoint |
| `module_22` (benchmark) | in `benchmark`: delete the user's `benchmark_runs` (`WHERE branch_id = '<id>'`). v0.4's `benchmark_schemas` has no owner column, so a schema cannot be tied to the user there — the privacy owner decides whether the schemas only their runs referenced go too |

Voice recording / voice clone (34 / 35) have no v0.4 store: nothing to clear.

A selected store whose target is not configured (06 without `--keycloak-export` included) is
`skipped` and makes the run exit 1 — a real run never passes with a store left out.

Usage, phases, the per-store behaviour and the hard constraints are §4–§5. The GDPR state is read
from v0.5's `privacy_compliance`; if it cannot be read, nothing runs.

### 3.5 Reconcile — go / no-go

The tool's report (`--report-dir`) is the reconciliation. Go only when:

- every selected store's round-trip check passed — a store `failed` or `stopped` names its
  reason; fix and re-run that leg (`-m`), every leg is re-runnable;
- the exclusions are the expected ones: `excluded` (erased / restricted / unmapped owner / asset
  gone), `unmapped_actors`, the v0.5-only `orphaned_v05_rows` — each count is a decision, not a
  failure, and is written into the record (§3.9);
- `erasure_reruns_on_v04` is empty, or §3.5a is done for every id in it;
- `erasures_awaiting_on_v04` is empty, or its list is handed to the privacy owner (§3.5a);
- no memvid user has `conflicts` (the run exits 1 on one: a file v0.4 changed after an earlier run
  kept v0.4's copy — compare it with v0.5's and replay by hand). A session v0.4 removed whole
  after a run wrote it (its retention sweep, a user's delete) is listed in `deleted_on_v04`
  instead: v0.4's decision, not brought back and not a failure;
- `consent_withdrawals_on_v04` is empty, or every line was cleared on v0.4 before the real run (§3.4);
- `keycloak_users.disable_failed` is 0 (the run exits 1 otherwise), and `accounts-disabled` holds
  the accounts expected (§3.5b); accounts are disabled even when the import failed;
- `lakefs_objects.missing_in_source` and `gone_in_source` are empty (the 04 leg stops before any
  object moves otherwise, and the dry run exits 1): every file a reversed `commit_history` row
  names was found in v0.5's lakeFS, and its object in v0.5's storage. Restore a listed one on v0.5
  first; one v0.5 cannot restore either is a decision to record (§3.9) -- re-run with
  `--accept-missing-in-source`, and hand `missing-in-source-on-v05` to the asset owner (the file
  stays unreadable on v0.4, as it is on v0.5);
- `keycloak_users.links_lost` is empty (the run exits 1 otherwise): an overwritten account kept its
  identity-provider links and client consents;
- on a v0.4 that served users before cutover, `keycloak_users.mcp_clients_disabled` is a number,
  not "not checked" (§3.5b);
- every §3.5b list (`retire-on-v04`, `personal-db-gone-on-v05`, `persons-gone-on-v05`,
  `content-gone-on-v05`, `accounts-disabled`, `memvid-set-aside`, `holds-restrictions`) is handled.

Data v0.4 holds beyond the plan is reported, never failed on (§4).

### 3.5a Re-run v0.5's erasures on v0.4 (late branch)

A user who asked v0.5 to erase them after cutover still has their **pre-cutover** data in v0.4
(the forward move copied it, the v0.5 erasure could not reach it). The tool withholds that user's
v0.5 data and their v0.5 erasure job, and lists their v0.4 ids in `<run_id>.erasure-reruns.txt`
(mode 600 — it names erased people; delete it once done). Before v0.4 opens, erase each on v0.4's
own module 33, directly on the v0.4 host (port 8033, ingress still closed; `$TOKEN` is that
host's `GD_INTERNAL_TOKEN`):

```bash
while read -r uid; do
  echo "$uid $(curl -sf -X POST -H "X-Internal-Token: $TOKEN" -H "X-User-ID: $uid" \
                    -H "X-Requested-By: rollback" "$V04_PRIVACY/erasure")"
done < <run_id>.erasure-reruns.txt
```

Each answer must be a **new job with `"status": "pending"`**. v0.4 looks only at the user's
newest job of any type: an `already_erased` or another job echoed back means nothing was erased —
find that job, resolve it, and submit again. (The tool keeps every job of these users in v0.5 so
that none of theirs is newest on v0.4.)

Follow each job to `completed` (`GET $V04_PRIVACY/erasure/jobs/{job_id}`); retry a
`partial_failure` (`POST .../erasure/jobs/{job_id}/retry`).

An erasure v0.5 had **accepted but not run** — `deferred` (a legal hold) or `pending_confirmation`
— has no v0.4 equivalent: the user's data is rolled back, the job is not. The tool lists them
with their state in `<run_id>.erasures-awaiting.txt` (mode 600). The privacy owner keeps that
list and submits each on v0.4 (the call above) when the hold is released, or when the user
confirms — v0.5's confirmation link no longer works after rollback, so the user is asked again.
v0.4 does not open (§3.7) while one is outstanding.

### 3.5b Assets destroyed on v0.5, holds and restrictions (late branch)

The tool keeps whatever v0.4 holds and v0.5 does not; it never deletes on v0.4. A "gone on v0.5"
list names only what v0.5 itself recorded as deleted — anything else v0.5 dropped (a MemVID
session, a single personal-DB record) is not recorded there and stays on v0.4 (§4). Every list
here is worked before v0.4 opens (§3.7).

- **`<run_id>.retire-on-v04.txt`** (`v0.4 id<TAB>asset_path<TAB>version_id`): assets destroyed or
  expired on v0.5 — v0.4 rows of reversed users whose destroy v0.5's `audit_log` records (v0.5's
  Module 04 deletes a destroyed asset's row), plus v0.5 rows past their destroy date. A live v0.4 still holds its
  pre-cutover copy active and indexed. Retire each
  through v0.4's own Module 04, as that user (direct port, ingress closed):

  ```bash
  H=(-H "X-User-ID: $uid" -H "X-Branch-ID: $uid")
  curl -sf -X POST "${H[@]}" "$V04_ASSETS/filearchive/$path/$version"
  curl -sf -X POST "${H[@]}" "$V04_ASSETS/delfile/$path/$version"    # destroy; clears its search index
  ```

  A 404 on the archive call means v0.4 never had it (a post-cutover asset): nothing to retire.

- **`<run_id>.personal-db-gone-on-v05.txt`** (`v0.4 id`): users whose whole personal database v0.5
  deleted — Module 25 logs every such delete in `personal_db_audit` (and refuses one it cannot
  log) — while v0.4 still has one. Remove it with v0.4 Module 25's own delete:
  `curl -X DELETE -H "X-Internal-Token: $TOKEN" "$V04_PERSONAL_DB/internal/gdpr/user/$uid"`.

- **`<run_id>.persons-gone-on-v05.txt`** (`v0.4 id<TAB>identity_id`): people the user deleted on v0.5
  (soft-deleted `Identity`, not rolled back) that v0.4 still holds. Delete each through v0.4
  Module 25's own identity delete, as that user (direct port, ingress closed) — it removes the
  seed `Face`s with their embeddings too, which v0.4's matcher keeps matching by `identity_id`
  if only the `Identity` vertex goes:

  ```bash
  curl -sf -X DELETE -H "X-User-ID: $uid" -H "X-Branch-ID: $uid" "$V04_PERSONAL_DB/personal/identity/$identity_id"
  ```

- **`<run_id>.content-gone-on-v05.txt`**: records and edges v0.5 expired (`SourceExpiry`) or
  that come from content a moderator flagged / removed — not rolled back, but v0.4 still holds and
  serves them (v0.4 has no sweeper, no `review_status` filter, and its status sync would undo an
  `archived`). The moderated asset's `commit_history` row and file go back as they are: v0.5's
  moderation hides content from search only, and its Module 04 still lists and serves the asset.
  Two line shapes, both in the user's v0.4 database:
  - a record, `v0.4 id<TAB>type<TAB>key`. Key is `version_id` (Source), `chunk_id` (Chunk),
    `entity_id` (Entity), `fact_id` (TemporalFact), `face_id` (Face), `trace_id` (FaceTrace),
    `group_id` (FaceGroup): `DELETE FROM <type> WHERE <key> = '<key value>'` (its edges go with it);
  - an edge between two records kept, `v0.4 id<TAB>edge type<TAB><out type>|<out key>|<in type>|<in key>`,
    for RELATION followed by `|["<relation>", "<source_version_id>"]`:
    `DELETE FROM <edge type> WHERE @out.<out key name> = '<out key>' AND @in.<in key name> = '<in key>'`,
    for RELATION adding `AND relation = '<relation>' AND source_version_id = '<source_version_id>'`
    (ArcadeDB has no `DELETE EDGE` / `DELETE VERTEX`).

- **`<run_id>.accounts-disabled.txt`** (`v0.4 id<TAB>reason`): v0.4 accounts the run disabled and
  logged out — kept, data and all, but unable to sign in. Reasons: `erased_on_v05`,
  `erasure_deferred` / `erasure_pending_confirmation`, `restricted`, `absent_on_v05` (an
  account v0.5 no longer has, however it went), and `not_migrated: <note>` (one the mapping file
  left out on purpose, with its note: v0.5 never had it). Service accounts are never disabled. A re-run
  keeps them disabled. The privacy owner reviews each: erased and awaiting ones stay disabled
  until §3.5a is done; a `restricted` one may be re-enabled within Art. 18; an `absent_on_v05` or
  `not_migrated` one is confirmed with its owner. Disabling stops sign-in and refresh, not an access token already
  issued: on a v0.4 that served users before cutover, rotate the realm's signing key and restart
  v0.4's Module 13 (it caches the keys) before §3.7 — a fresh v0.4's keys never signed a token.

- **`<run_id>.mcp-clients-disabled.txt`** (`client_id<TAB>owner v0.4 id`): an MCP agent signs in as
  its Keycloak client (client_credentials), not as the person who registered it, so disabling that
  person leaves the agent working. With `DST_MCP_REDIS_URL` set to v0.4 Module 27's Redis
  (`redis://<v0.4 Module 02>:6379/3`), the run reads who registered each client
  (`mcp:agent-owner:<client_id>`, read only) and disables the clients of every disabled account,
  read back. Without it the report says `not checked`; a fresh v0.4 has no agents. Re-enable a
  client in the realm's admin console once its owner is re-enabled.

- **`<run_id>.memvid-set-aside.txt`** (paths): the v0.4 copies of sessions that grew on v0.5,
  moved aside (`.<name>.v04-before-rollback`). v0.4's retention and session delete never touch
  them; delete them once §3.6 is verified, with the `.<name>.rollback-sha256` markers beside them
  (`find <v0.4 Module 26 root> -name '.*.rollback-sha256' -delete`) — a later forward
  re-migration stops on any file it does not know.

- **`<run_id>.holds-restrictions.txt`** (`v0.4 id<TAB>hold|restricted|objection:<purpose>|ccpa:<request_type>`): v0.4 has no legal-hold or
  Art. 18 table, so nothing there enforces them. While any `hold` line stands, turn v0.4's
  retention auto-delete off for the categories that would purge held data (`X-Internal-Token: $TOKEN`, `PUT
  $V04_PRIVACY/retention/policy` with `[{"data_category": "memvid_sessions", "auto_delete": false},
  {"data_category": "benchmark_runs", "auto_delete": false}]`). For `restricted` users the privacy
  owner decides how to restrict processing on v0.4 (e.g. disable the account in Keycloak). An
  `objection:<purpose>` (Art. 21, no data deleted) has no gate on v0.4 either: the privacy owner
  checks it still stands on v0.5 and stops that processing for the user on v0.4. The same for a
  `ccpa:opt_out_of_sale` / `ccpa:limit_sensitive` request (its current value is the user's
  Keycloak attribute on v0.5).

### 3.6 Verify v0.4 serves

Service health on the v0.4 host, then sign in as a real migrated user and read their data with the
migration's `check_as_user.py` (read-only) — on the late branch, pick a user whose v0.5-era writes
the data step carried, and confirm they are there. It reads the API version from `/health`, so it
runs against either gateway: run it as the same user on v0.5 and on v0.4 and compare the totals
(upload history, people, memory timeline).

```bash
python3 deployment/tools/data-migration/check_as_user.py <v0.4 gateway URL> <username>
```

The thumbnail check needs v0.4's thumbnail worker to reach the presigned S3 URL (v0.4's
published S3 address); a 502 there with the other checks passing is that network path, not data.

### 3.7 Open v0.4's ingress

Point the front proxy / DNS at the v0.4 gateway. This is the end of the outage window.

### 3.8 Leave v0.5 as it stands

Keep v0.5's ingress closed; do not lift the freeze to "tidy up" (`v05-freeze-export.sh thaw`
refuses without `--rehearsal`: it is for rehearsals on a test v0.5). Its stores and its backup are
the safety net for anything the data step left out (orphaned v0.5-only data, §6): nothing on
v0.5 is deleted by this procedure. Decommissioning v0.5 is a separate decision.

### 3.9 Record

Into the release's change record: the trigger decision and branch, each step's timestamp, the freeze
time, the data step's report (per-store checks and the exclusion counts), the `check_as_user`
result, and every go / no-go call.

---

## 4. What the data step does, per store

| Store | Module | What the tool does |
|---|---|---|
| PostgreSQL — `personal_db`, `asset_management`, `benchmark`, `privacy_compliance.gdpr_erasure_jobs` | 03 | **Reverse.** Undo the forward rewrites: `database` name, owner column mapped back, `event_id` recomputed for the v0.4 owner, serial ids dropped (v0.4 assigns its own). The forward tool's per-row decisions are mirrored: rows of destroyed / expired assets stay out of `commit_history`, and a `benchmark_runs` row is reversed only when the schema it points at is — a schema whose owner is unmapped or restricted but that another reversed user ran on goes back without its owner (`detached`), as v0.5's own delete keeps it; an erased owner's, or one whose withdrawal v0.5 has not finished, never does. UPSERT on the natural key, so a re-run rewrites rather than duplicates; `audit_log` (no natural key) is matched by content (§9). Flagged and removed chunks / sources are orphaned in the ArcadeDB leg. |
| ArcadeDB per-user personal | 25 (owned by; the tool selects it with `-m 24` -- 24 is the operational module, arcadedb-server, the data host build.py backs up and freezes) | **Reverse.** Reuses a v0.4 user database that exists (creating only the boundary types it lacks), provisions one that does not. A backfilled TemporalFact's dates are restored from `time_start_raw` / `time_end_raw` — a fact the backfill never reached keeps its own dates; the v0.5-era temporal props (REVERSIBILITY §1: canonical dates, the v2 contract props, `ref_terms`, `confirmed_active_hi`) dropped; derived TemporalFacts (temporal-v2 inferences, `derived=true`) and v0.5-only document types orphaned. A person deleted on v0.5 (`identity_status='deleted'`, a soft delete v0.4 cannot express) is orphaned with its seed faces, as are records and edges of a source past its v0.5 `SourceExpiry` and entities only such sources mention (v0.4 has no sweeper) and moderator-`flagged` / `removed` chunks / sources (an `archived` copy would be reactivated by v0.4's status sync); a v0.4 copy of a deleted person lands on `persons-gone-on-v05`, of expired or moderated content on `content-gone-on-v05`, any other v0.4 copy is kept. An existing edge v0.5 changed is rewritten, a property v0.5 unset removed. |
| v0.5-only schema | — | **Orphan.** GDPR/CCPA legal records other than the erasure jobs, `moderation_flags`, realtime audio, `TemporalJob` / `SourceExpiry`, temporal-v2 props — no v0.4 target. Skipped; never written into v0.4, never deleted from the live v0.5 store. |
| Keycloak accounts | 06 | **Replay.** The forward move rewrote each account's id to its v0.5 sub; the replay writes it back under the v0.4 sub the mapping gives, so the account and the reversed data agree; `partialImport` into the v0.4 realm from a `kc.sh` export (§3.4). An account changed on v0.5 (password, consent, email) overwrites its v0.4 self — recreated, so its v0.4 identity-provider links and client consents are carried over and read back, and its sessions end; one another v0.4 user holds the id, username or email of is a conflict. |
| lakeFS objects + history | 04 | **Replay.** Bytes and history with the **same commit ids**, seed photos included (found on main and on each user's own branch). No v0.4 repository: created and restored from v0.5's dump, then each reversed user's branch renamed to their v0.4 sub and every other user's branch deleted. A live one: main and each reversed user's branch grafted (missing commits, branches created / fast-forwarded); a diverged v0.4 branch, or one with uncommitted changes, stops the leg. Verified per planned `path@commit`. |
| MemVID files + redis session index | 26 | **Replay.** Files byte-identical (sha256-checked, mtime kept) and the session index, written as Module 26's uid 10026. A session grown on v0.5 replaces its v0.4 file, which is kept beside it (`.<name>.v04-before-rollback`); a re-run replaces only files a run wrote itself (`.<name>.rollback-sha256`), and a session whose file v0.4 changed since keeps its v0.4 file and index. |

Every store is **verified** — including the replayed ones. The tool re-queries what v0.4 actually
holds and compares it against the plan; "copied" is never assumed to mean "correct". Data v0.4
holds beyond the plan (an unexpected type, an edge a user deleted in v0.5) is reported in the
check's detail, never failed on: the tool does not delete from a running v0.4.

---

## 5. Running the tool

Endpoints come from the environment only, never the command line. **Direction is reversed from
data-migration**: `SRC_*` is the v0.5 host (read), `DST_*` is the v0.4 host (write). Never share
an env file between the two tools. When v0.4 has no lakeFS repository, the tool creates one at
`DST_LAKEFS_NAMESPACE` — inheriting the v0.5 namespace is refused, because on shared storage it
would place both repositories on one namespace. A running v0.4 Module 04 has already created its
repository at `s3://<bucket>`: leave `DST_LAKEFS_NAMESPACE` unset (or set to that), and the tool
grafts onto it — a branch still on lakeFS's own first commit is moved to the v0.5 head.

```bash
python rollback.py all      --mapping <csv> --i-am-on-an-isolated-host    # reverse + replay; verify as each store lands
python rollback.py reverse  -m 03 --dry-run --mapping <csv> --i-am-on-an-isolated-host  # plan + verify-readiness only
python rollback.py replay   -m 06 --keycloak-export <dir> --mapping <csv> --i-am-on-an-isolated-host  # the 06 accounts
```

| phase | runs |
|---|---|
| `all` | 24 03 06 04 26 |
| `reverse` | 24 03 (the transform-reversal stores) |
| `replay` | 06 04 26 (the preserved-id/bytes stores) |

`-m` narrows within a phase. `--mapping` is the same identity CSV the forward move used and
approved (it decides who maps back to whom). `--dry-run` plans and writes nothing. The round-trip
checks are a byproduct of every leg, so there is no standalone verify phase.

Hard constraints:

- **The v0.5 backup is never read-modified or deleted.** The tool may write to the live v0.4
  store; the backup is the safety net that makes an irreversible live change recoverable.
- **Orphaned v0.5-era data stays in v0.5** — orphaned, not destroyed, consistent with the matrix.
- **GDPR filtering, fail closed.** An erased user's data is never rolled back; an Art. 18
  restricted user's is held back unless `--allow-restricted`. Legal records (`gdpr_erasure_jobs`,
  the audit tables) are kept for erased users too, except a v0.5 erasure job of a user v0.4 still
  holds — that erasure is re-run on v0.4 instead (§3.5a) — and a job in a state v0.4 cannot parse
  (`deferred`, `pending_confirmation`, `expired`, `consent_withdrawal`), which is held back. Export /
  DSAR records and `pending` / `in_progress` jobs also stay in v0.5: v0.4's `POST /erasure` reads only
  the user's newest job of any type, so either would answer or block a later erasure there. The state is read from v0.5's `privacy_compliance`; if it cannot be read, **nothing
  runs**.
- **A missing v0.4 user database is provisioned by v0.4's Module 25** (`DST_PERSONAL_DB_URL`,
  `POST /internal/db/init`), so it carries the search indexes; without the URL the 24 leg fails
  that user rather than create a database with raw DDL. If the database does not then appear on
  `DST_ARCADEDB_URL`, that Module 25 writes elsewhere (possibly v0.5's ArcadeDB) and the user stops.
  A database v0.4 already has is never sent to it, so a wrong URL stops at the first missing one.
- **An unfinished consent withdrawal holds that store back** (the newest job per user and store
  decides): the user's MemVID (26), face layer (25) or benchmark rows (22) are not carried to v0.4,
  and the line is on the consent-withdrawals list. Finish the v0.5 delete with the store's own
  endpoint (`DELETE <module>/internal/gdpr/{memory/user|faces/user|benchmark/user}/<v0.5 id>`,
  `X-Internal-Token`) — not Module 33's `/erasure/jobs/{id}/retry`, which runs the full-erasure
  path and deletes the user's v0.5 account.
- **SRC ≠ DST guard.** A run whose v0.4 ArcadeDB / PostgreSQL / Redis / MemVID root / lakeFS
  repository is the v0.5 one (loopback aliases and Redis's implicit db 0 included) stops before
  writing. Keycloak is not covered — the source is an export, not a URL — so check
  `DST_KEYCLOAK_URL` is the v0.4 server yourself.
- **Isolated-host guard.** `--i-am-on-an-isolated-host` is required; in a real rollback the
  operator passes it knowingly, having closed v0.5 (§3.1–3.3) and kept v0.4 closed.

---

## 6. What a rollback gives up (state this to stakeholders)

Falling back is **feature regression plus orphaned v0.5 data**, not a clean undo:

- **Feature areas gone** (v0.4 does not have them): temporal (module 25), privacy/CCPA (module 33),
  guardrail expansion (module 23), inference (module 35), MCP `docagent` (module 27). These are
  coupled to the new schema, so they cannot be reverted independently of the data layer.
- **v0.5-era data orphaned**: written into the new additive properties/tables, invisible to v0.4,
  left in place on the v0.5 host (not destroyed).
- **Writes after the freeze**: not carried (§3.3), and on the early branch no v0.5 write is.
- **Accounts created on v0.5**: a user who signed up after cutover has no v0.4 id, so the mapping
  maps nothing back to them and their account and data are `unmapped` — left on v0.5. To carry
  them, add an identity row (`<sub>,<sub>`) per such user to the mapping before §3.4; their id is
  free on v0.4, so the replay creates the account under it.
- **v0.5's improved behaviour on existing routes** (e.g. module 13 `search.py`): v0.4 runs its own
  older equivalents; no router was deleted, so service continues, just without v0.5's improvements.

---

## 7. Disaster branch — v0.4's own store is compromised

v0.4 has **no backup mechanism** — the backup sidecars and `build.py --backup` /
`--restore` are v0.5-era — and the migration takes no snapshot of v0.4 before cutover. So v0.4
cannot be restored to itself; **v0.5 is the only copy** of what the migration moved.

1. **Rebuild an empty v0.4** from its release code on its host (or a replacement; use a build
   whose dependencies are pinned, an unpinned one can fail to start on today's packages), Module 25
   running (the tool provisions each user database through its `/internal/db/init` —
   `DST_PERSONAL_DB_URL`), stores empty, Keycloak realm config from the repo (`keycloak_realm_config` is `rebuild`), and set the
   realm's unmanaged attributes to `ADMIN_EDIT` (§3.4).
2. **Run the data step (§3.4) against it.** With no v0.4 user database / lakeFS repository there,
   the tool provisions them and reverses all of v0.5's mapped data — the migrated v0.4 data and
   v0.5's own writes alike. Module 04 creates the lakeFS repository at startup, which the
   tool grafts onto; leave `DST_LAKEFS_NAMESPACE` unset (§5).
3. Reconcile (§3.5), verify (§3.6), open v0.4 (§3.7).

If v0.5's stores are damaged too, restore **v0.5** from its own backup first (`build.py --restore`,
checked with the [restore-verify](../../restore-verify/README.md) tool), then
**re-apply the erasures** completed since the oldest archive restored
([restore-verify, *After any restore: re-apply erasures*](../../restore-verify/README.md#after-any-restore-re-apply-erasures):
export the ledger before restoring, `POST /gdpr/admin/erasure/reapply` after) and wait for those
jobs, and only then run the steps above from the restored v0.5. Skipped, a restored v0.5 still
holds users who had been erased, and the data step would carry them into v0.4.

**What this branch cannot bring back** — v0.4 data the migration never moved, because v0.5 never
held it (`inventory.yaml`):

- `retain_read_only`: `pg_guardrail_violations`, `logs`, `nfs_aiml_and_training`,
  `pg_raptor_legacy_asset_tables` — kept only on the v0.4 host, so lost with it;
- `exclude`: e.g. `mlflow`, `voice_biometrics`, `pg_benchmark_experiments`, the transient Redis
  sets — out of the migration entirely;
- the data of users erased on v0.5 (prohibited, by design).

Closing that gap needs a **one-time cold copy of v0.4 taken before cutover** (Keycloak export,
`pg_dump`, ArcadeDB backups, Redis RDB, lakeFS objects, MemVID, and the `retain_read_only` stores)
— the migration did exactly this once for its own rehearsal (data-migration `DETAILS.md`), but its
RUNBOOK does not require it. Until it does, this branch accepts the loss above.

---

## 8. Rehearsal

- **Venue**: never the production v0.4 or v0.5 hosts. A sandbox or a fresh isolated VM
  simulating the v0.4 + v0.5 dual-stack, using the migration tool's `rehearsal.py` synthetic
  pattern (scrubbed data, `rh<tag>` names, refuses anything it did not create), with a front
  proxy in front of both gateways so §3.1 and §3.7 are real switches.
- **Cover every branch**: early (§3 without §3.4), late (v0.5 given writes after the cutover —
  uploads, chat turns, an erasure request — so the data step and its GDPR rules have something to
  carry), and disaster (§7: an empty v0.4 provisioned by the tool; plus a damaged v0.5 restored from its
  backup and checked with restore-verify first). Run the data step `--dry-run` first, then real.
- **Record**: as §3.9 — the step timestamps (the outage window is the rollback's RTO), the freeze
  time, the per-store checks, the exclusion counts, the `check_as_user` result, every go / no-go.

---

## 9. Caveats

- **The running host's schema can diverge from the code.** The matrix and this runbook are the
  *designed* baseline; a live host holds whatever was actually applied (an init SQL file may never
  have run on it). Ground a real rollback on the live store, not on the document alone.
- **The data layer is not pinned by a tag.** The v0.4 tag identifies its *code*; the data a
  rollback restores is the store's state at rollback time. Both layers must be recorded together.
- **`audit_log` is matched by content.** It has no natural key to UPSERT on, so each v0.5 row is
  matched against v0.4's rows of the same content, one copy each, and only the rest is inserted
  (`already_in_v04` in the report). Two genuinely identical events, one on each side, count as
  one.
- **Actor columns outside the mapping dangle.** An `audit_log.username` that is not in the mapping
  is kept as a v0.5 id with no v0.4 account — a known limit of the rollback.
- **The freeze is partial by design.** It covers 04/26 writes; everything else is stopped by
  closing ingress (§3.1). Skipping §3.1 leaves 15/25/33/Keycloak writing during the data step.

---

## 10. For the next release's rollback

This runbook and the tool are pinned to the v0.5 ↔ v0.4 schemas. For a later release,
rewrite what is version-specific and keep the rest.

**Rewrite** — the tool's per-release tables, from the new forward tool and the two schemas:

- `reverse_postgres.TABLES` (natural keys, owner columns, the v0.4 enum shapes such as
  `V04_JOB_STATUS`, which tables are legal records);
- `reverse_personal_db` (`BACKUP_PROPS` / `BACKFILL_PROPS`, `EDGES` and `EDGE_DISCRIMINATORS`,
  the v0.5-only types) — the drift-guard tests fail when the service code adds a property;
- `replay_objects` / `replay_memvid` / `replay_keycloak` key layouts, and `scope.py`;
- this runbook's §4 table and §6.

**Reuse** — the model and the safety rails: reverse / replay / orphan per store; a re-query
verify per store; GDPR fail-closed with the erasure re-run list; `--dry-run`; the isolated-host
and SRC≠DST guards; the JSON report; and the §3 flow (close ingress → drain → freeze → data
step → reconcile → open).
