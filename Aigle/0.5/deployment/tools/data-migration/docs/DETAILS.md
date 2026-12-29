# Data migration tool: rules and details

How the tool decides what moves and what happens to it on the way, store by store. The operator's guide is [README.md](../README.md).

The tool is one-shot: it has no module number, is not in `build.py`, and is not one of the v0.5 deployable units.

Contents: [What it migrates](#what-it-migrates) · [Identity mapping](#identity-mapping) · [What is left out](#what-is-left-out-and-why) · [What changes on the way](#what-changes-on-the-way) · [Keycloak accounts](#keycloak-accounts) · [MemVID memory](#memvid-memory) · [Module 04 files](#module-04-files) · [Temporal facts](#temporal-facts) · [Re-runs and safety](#re-runs-and-safety) · [Logs and reports](#logs-and-reports) · [Rehearsal](#rehearsal) · [Limits](#limits) · [All options](#all-options) · [Measure and config-diff](#measure-and-config-diff)

## What it migrates

[`inventory.yaml`](../inventory.yaml) classifies every store as **migrate**, **rebuild**, **retain_read_only** or **exclude**. Each entry also records the owner, schema, volume, sensitivity, retention, downtime and the reason for the decision. It is built on the platform's GDPR data inventory, and a unit test fails if a store in that inventory is left unclassified.

This version migrates eight stores:

| Store | Module | What moves |
|---|---|---|
| `arcadedb_personal`: per-user ArcadeDB databases `user_<sub>` | 25 | The personal index (chunks, sources, entities, temporal facts and jobs) and the face/identity layer (faces, traces, groups, identities, merge/undo history). |
| `pg_gdpr_records`: PostgreSQL `privacy_compliance` | 33 | Consent history, erasure/export jobs, access log, restriction and objection logs, legal holds. |
| `pg_moderation_flags`: PostgreSQL `guardrails.moderation_flags` | 23 | Moderation flags. |
| `pg_personal_db_events`: PostgreSQL `personal_db` | 25 | The deletion audit and the indexing dedup table. |
| `pg_benchmark_owned`: PostgreSQL `benchmark` | 22 | `benchmark_schemas` (owner `owner_id`), then `benchmark_runs` (owner `branch_id`, 90-day retention). |
| `keycloak_users`: accounts of the realm | 06 | Ids, password hashes, attributes (consent), role and group memberships. Only with `--stores keycloak`. |
| `memvid` + `redis_memory_index`: Module 26 memory | 26 | MemVID files and the Redis session index that lists them. Only with `--stores memvid`. |
| `object_storage_assets`: Module 04 files | 04 | The lakeFS history with the same commit ids, the files that may move, and `commit_history` / `audit_log` (with `postgres`). Only with `--stores objects`. |

Decisions recorded in the inventory:

- **Face layer:** it moves for every user, whatever their `face_detection` consent. v0.4 detected faces without asking, and they are already in use. v0.5's face-consent rules apply from then on.
- **Legal holds** move open and released, so an open hold keeps blocking erasure on v0.5.
- **Moderation flags:** cleared flags follow the 90-day policy, flagged and removed ones the 1095-day policy. `event_id` is cleared, because the v0.4 `audit_events` it points at are not migrated. The table is reported as absent where it isn't deployed.

## Identity mapping

v0.5 has no tenant or workspace model yet. A tenant is still one Keycloak user (`sub`) with one database, `user_<sub>`. The mapping is therefore a CSV of user → user, written and approved before the run:

```csv
source_user_id,target_user_id
<v0.4 sub>,<v0.5 sub>
```

The Keycloak step keeps each account's id when the mapping maps it to itself, so the usual mapping is the identity. It still has to be listed explicitly; `keycloak-mapping <export>` drafts it.

The file is refused as a whole if it could broaden access, that is, when:

- a source user appears twice;
- two source users map to one target user;
- two ids collapse to the same database name (Module 25 turns every character outside `[A-Za-z0-9_]` into `_`);
- an id contains characters a Keycloak `sub` never has.

A v0.4 user who has data but no row in the mapping is **unresolved**. Their data is not migrated, a full run exits 2, and they are listed in the report: ArcadeDB databases under `unresolved_databases`, MemVID directories under `unresolved_directories`, PostgreSQL rows under `stopped_users`.

### Users left out by decision

To leave a user out on purpose (test accounts, an account deleted from Keycloak), give it an empty target and a note saying why, in a third `note` column:

```csv
source_user_id,target_user_id,note
<v0.4 sub>,<v0.5 sub>,
my-test,,test data
```

- The note is required.
- Every store leaves the user's data out, legal records included, counted as `by_decision`.
- The report header lists each exclusion with its note (`excluded_by_decision`). `excluded_databases` and `excluded_directories` show which ArcadeDB databases and MemVID directories that covers.
- The user is no longer unresolved, so a full run can succeed. A user who is missing from the file still stops it.
- `--users` refuses a user who is left out.
- An erasure request still wins: an erased user stays `prohibited`.

### GDPR state of each user

The GDPR state is read from v0.4's `privacy_compliance`. If it cannot be read, nothing is migrated.

| Subject | Personal data | Legal records (consent, erasure jobs, access/restriction/objection logs, legal holds, deletion audit) |
|---|---|---|
| Erasure requested (any `gdpr_erasure_jobs` row with `type = 'erasure'`) | Not migrated, even if the mapping lists them | Migrated with the **original** id. No v0.5 account will exist for them, and they are never tied to one. |
| Art. 18 restriction in force | Held back unless `--allow-restricted` | Migrated, owner mapped |
| Mapped | Migrated, owner rewritten | Migrated, owner rewritten |
| Left out by decision | Not migrated (`by_decision`) | Not migrated (`by_decision`) |
| Not mapped | Not migrated (reported) | Not migrated (reported) |

## What is left out, and why

Every record the tool reads is counted, and each record left out is counted under one of these reasons:

| Reason | What it means |
|---|---|
| `expired` | ArcadeDB: the record belongs to a source whose `SourceExpiry` has passed (`state` is not `pending`, or `expires_at` is in the past). That covers the source, its chunks, faces, traces, groups, temporal facts, jobs and job segments, entities that only expired sources mention, and edges carrying that `source_version_id`. PostgreSQL: the row is older than an auto-deleting retention policy, for example the 365-day access log. |
| `erased` / `restricted` | See the GDPR table above. |
| `by_decision` | The owner is left out by decision in the mapping. |
| `foreign_owner` | A `branch_id` names someone other than the database's owner. The job's segments are left out with it. |
| `endpoint_not_migrated` | An edge to a record that was left out. |
| `no_key` | A record without its unique key. It cannot be matched one to one, so it cannot be copied idempotently. |
| `duplicate` | A second identical edge between the same two records. |
| `parent_not_migrated` | A benchmark run whose schema is not in the target, because the schema's owner was erased, restricted or not mapped. |

Also:

- A database or table that does not exist in the source is reported as `no_data`, for example `benchmark` where Module 22 never ran.
- A source `gdpr_access_log` that is still the empty placeholder table (no `accessor_id`) is `no_data` while empty. If it holds rows, the table stops, because its rows need mapping by hand.
- Export jobs lose their `download_urls`. Those links are bearer access to the user's files, and they expired after 72 hours anyway.

## What changes on the way

- **ArcadeDB:**
  - The database name becomes the target user's.
  - `branch_id` on `TemporalJob` and `SourceExpiry` is rewritten to the target user.
  - Everything else is copied exactly: timestamps, statuses (an archived source stays archived), identity states (merged and deleted stay as they are), undo history, and extractor, normalizer and model versions.
  - No reindexing is needed. ArcadeDB maintains its vector and full-text indexes as records are inserted, and the target schema is v0.5's own, created by the v0.5 Module 25 (`POST /internal/db/init`).
- **PostgreSQL:**
  - The owner column is mapped.
  - Actor columns (`requested_by`, `accessor_id`) are mapped when the actor is in the mapping and kept otherwise. A pilot (`--users`) maps them from the whole mapping too: it chooses whose rows move, not how a row's references to other accounts are rewritten. Actors whose accounts a later run brings are counted as `actors_outside_run`.
  - Serial ids are reassigned by the target.
  - `personal_db_audit.database` follows the new owner.
  - `personal_index_events.event_id` is recomputed for the new owner. Without that, v0.5 would not recognise an asset version as already indexed.
- **Keycloak:** the account id becomes the target user's (the same id under an identity mapping).

## Keycloak accounts

### Exporting v0.4's accounts

The Admin REST API cannot read password hashes, so the source is a Keycloak export of the v0.4 realm. Make it during the login freeze, in a **one-shot container** of the same Keycloak image, pointed at the v0.4 Keycloak database:

```bash
KC_URL=jdbc:postgresql://keycloak-db:5432/keycloak  # trufflehog:ignore
mkdir -m 700 kc-export && chmod 777 kc-export      # Keycloak's image writes as uid 1000; tightened below
docker run --rm --pull=never --network <v0.4 docker network> \
  -e KC_DB=postgres -e KC_DB_URL=$KC_URL \
  -e KC_DB_USERNAME=keycloak -e KC_DB_PASSWORD=... \
  -v "$PWD/kc-export:/export" quay.io/keycloak/keycloak:26.6.2 \
  export --dir /export --realm dhtsolution --users different_files
sudo chown -R "$(id -u):$(id -g)" kc-export && chmod -R go-rwx kc-export
```

- The database settings are the ones in Module 06's `docker-compose.yml` (`KC_DB_*`, `KEYCLOAK_DB_*` in its `.env`).
- **Do not** run `kc.sh export` inside the running `raptor-keycloak-<ver>` container. Tried in the rehearsal, it rebuilds and persists that container's server configuration ("Changes detected in configuration. Updating the server image"), and with a file database (dev mode) it cannot open the database the server holds.
- The export holds every account's password hash and consent attributes. Keep it like a credential store, never in git or a ticket, and delete it once the Keycloak step is reconciled. It is registered in the GDPR inventory as `migration_keycloak_export`.

Then:

```bash
python -m app keycloak-mapping ./kc-export > mapping.csv          # review and approve
python -m app run --mapping mapping.csv --stores keycloak --keycloak-export ./kc-export --keycloak-overwrite-existing --dry-run
python -m app run --mapping mapping.csv --stores keycloak --keycloak-export ./kc-export --keycloak-overwrite-existing
python -m app reconcile --mapping mapping.csv --stores keycloak --keycloak-export ./kc-export
```

### What the step does

Checked on Keycloak 26.6:

- **Import:** through the Admin API's `partialImport`, skipping accounts that already exist. The id, `createdTimestamp`, attributes and password hashes are kept, so a user signs in on v0.5 with the same password and gets the same `sub`. Sessions are not migrated; users sign in again after cutover.
- **No new permissions:** `partialImport` would *create* a role it does not know. So realm roles, client roles and groups the v0.5 realm does not define are removed from the user first and listed in the report under `dropped` (`role:`, `client:`, `group:`).
- **Attributes:** a realm without Module 06's `unmanagedAttributePolicy: ADMIN_EDIT` silently drops every custom attribute, including the `gdpr_consent_*` consent state. The tool checks the target's user profile first. If any source attribute would be lost, nothing is imported and the report names the attributes. `locale` is only kept when the realm has internationalization on, which Module 06's realm does not; pass `--keycloak-drop-attribute locale` to drop it knowingly. Dropped attributes are listed per user.
- **Read back:** after the import every account is read back and compared. A difference is reported as a conflict.
- **Left out:** service accounts (v0.5's realm import creates its clients), client consents and identity-provider links (re-established at sign-in), erased users, restricted users (unless `--allow-restricted`), users left out by decision, and unmapped users (`stopped_users`).
- **Conflicts** are reported and not overwritten: an existing account with the same id but other values, or another account with the same username or email. Module 06's realm import itself creates a few users. If the v0.4 export has them with other values, they show up here.
- **`--keycloak-overwrite-existing`** lets v0.4 win for those seeded accounts. An existing account with the same id **and the same username** is replaced by the v0.4 account (`partialImport` with `ifResourceExists=OVERWRITE`) and counted as `overwritten`, so its users keep the password they use on v0.4. A different username under that id, or a username or email that another account holds, is still a conflict. This migration uses it.
- **`reconcile`** also reports erased accounts present in the target (`erased_present_in_target`), and restricted ones copied there without `--allow-restricted` (`restricted_present_in_target`). It looks under the source id and the mapped id, from the whole mapping even in a pilot. Under the mapped id only a copy counts (same username and creation time), not an account v0.5 already had.

## MemVID memory

Module 26 keeps each user's memory in `<root>/user_<id>/`: session shards `session_<sid>_<n>.mv2`, `long_term_<n>.mv2` and `media/<type>_<hash>.mv2`, each with a `.meta.json` sidecar. It lists a user's sessions from Redis (`memory:sessions:<id>` and `memory:session:<id>:<sid>:{created_at,turn_count}`), not from the directory. So the step moves both.

- **Files** are copied byte for byte, checked by sha256, written atomically, mode 600 in a 700 directory, with their **mtime kept**. Session retention expires a session by its newest shard's mtime, and a fresh mtime would restart that clock.
- **Index:** each migrated session's index entry is copied under the target user. A session whose index entry is missing in the source gets one scored by its newest shard's mtime (`index_rebuilt` in the report).
- **Retention:** sessions past the `memvid_sessions` retention policy (read from v0.4's `gdpr_retention_policies`, when it auto-deletes) are not copied. Long-term and media stores have no retention and move as they are.
- **A 0-day policy** purged nothing on v0.4 (Module 26 takes `older_than_days` >= 1), so it is never taken at face value silently:
  - `run --dry-run` plans every session as left out and fails (`ok: false`);
  - `run` and `reconcile` stop until the policy is fixed or `--memvid-retention-zero-expires` confirms it;
  - those sessions are counted as `retention_zero`, per user and in the report's `memvid.retention_zero`, and `reconcile` fails if any are in the target;
  - they stay in the source (this tool deletes nothing there), so a corrected policy and `run --resync` bring them over. Settle them before the source is shut down.
- **Unknown files:** a file of a kind not listed above stops that user until someone classifies it.
- **Ownership:** both roots must be local paths where the tool runs. Mount the v0.4 volume read-only and the v0.5 volume (e.g. over NFS). Run as Module 26's user, **uid 10026** (`DST_MEMVID_UID` if v0.5 uses another). The tool refuses to write under any other uid, and stops a user whose target directory belongs to another uid (a dry run already says so), because Module 26 could not read the files. The root's owner is not checked: v0.5's root is root-owned and 777 (Module 26 does not chown it, see its Dockerfile), and Module 26 creates each user directory itself.
- **Bookkeeping:** `.migration-ledger.json` in each target user directory holds the claim (source user as a SHA-256) and each written file's sha256. Module 26 ignores it. A file changed on v0.5 since it was written is a conflict and is never overwritten.
- **A target directory already in use** (files this tool did not write, e.g. a test login on v0.5 before the migration) stops that user. `run --memvid-overwrite-existing` replaces them instead, and deletes nothing:
  - it claims the directory first, then moves those files (locks aside) to `<root>/.migration-replaced/user_<target>-<run_id>/`, keeping their bytes and mtimes. Module 26 only opens `user_<id>/`, so it no longer sees them;
  - it saves the target user's session index there as `redis-index-<run_id>.json` and removes those entries. The copied index is written with `SET NX`, so a session with the same name would otherwise keep v0.5's `created_at` and `turn_count`;
  - the ledger records where they went. A run interrupted while moving them stops the next run until it is given the option again, which finishes the move;
  - `run --dry-run --memvid-overwrite-existing` only counts them (`replaced_files`, `replaced_sessions`, `replaced_to` per user).

  Make sure the user is not logged in on v0.5 meanwhile. To undo, move the files back and restore the entries from the JSON.
- **Across hosts:** the target root and `DST_REDIS_URL` must be v0.5's own volume and Redis, because the target checks above read them. When the two volumes cannot be mounted on one host, copy the **source** user directory to the v0.5 host and run there with v0.5's volume mounted. Never point `DST_MEMVID_ROOT` at a copy of the target: the checks would pass against the copy.
- **Ids inside frames:** `.mv2` frames are not rewritten. Compaction frames store a `user_id` that Module 26 never reads; under a mapping that changes ids, they keep the v0.4 id.

```bash
docker run --rm --user 10026:10026 --env-file migration.env \
  -v 26-memory-service_memvid_storage:/memvid-src:ro -v /mnt/v05-memvid:/memvid-dst \
  -v "$PWD/mapping.csv:/work/mapping.csv:ro" -v "$PWD/reports:/work/reports" \
  raptor/data-migration:<RAPTOR_VERSION> run --mapping /work/mapping.csv --stores memvid
```

`26-memory-service_memvid_storage` is the v0.4 volume's name (as in the GDPR inventory; check `docker volume ls`), and `/mnt/v05-memvid` is the v0.5 volume mounted on this host. Use them with `SRC_MEMVID_ROOT=/memvid-src`, `DST_MEMVID_ROOT=/memvid-dst` and `SRC_REDIS_URL` / `DST_REDIS_URL` (`redis://:<password>@<host>:6379/0`) in the env file. The reports directory must be writable by uid 10026.

## Module 04 files

Every asset's `version_id` is the lakeFS commit that wrote it, and Module 25, the face pipeline and the asset tables all store version_ids. Re-uploading the files into v0.5 would give them new commit ids and break every one of those. So the lakeFS repository moves with its history, in three parts.

1. **Objects** (`run --stores objects`, any time, repeatable). The data objects that may move are streamed from v0.4's S3 to v0.5's, at the same place in the storage namespace. Each copy is checked against lakeFS's MD5 and carries it as `x-amz-meta-md5`, so a re-run skips what is already there. What moves:
   - each `commit_history` row of a migrated user whose asset is not `destroyed` or past its `destroy_date`: its primary file and associated files, each at its own version;
   - each migrated user's identity photos (`identity/<user>/…`), every version.

   Nothing else moves. That means no files of erased users (erasure deletes their rows, so their files are unattributed; the report counts `unattributed_objects`), and no destroyed, expired, restricted, unmapped or left-out ones. On v0.5 those read as **410 No data**.
2. **History** (`--restore-refs`, once, in the freeze). The tool:
   - refuses a source branch with uncommitted changes;
   - runs lakeFS's refs dump on v0.4 (it writes its metadata files into v0.4's storage namespace, `_lakefs/`; that is lakeFS's own bookkeeping, not data);
   - copies the repository metadata (`_lakefs/`);
   - creates a bare repository on v0.5 and restores the refs into it;
   - checks that the head commit matches.

   A target repository that already exists with another history is refused. Delete it (its storage stays) to restore again.

   **A target repository already in use** (`--graft-refs` instead of `--restore-refs`): lakeFS restores only into a bare repository (`can only restore into a bare repository`), so the tool writes the history in with lakeFS's `CreateCommitRecord` API instead, and nothing of the target is deleted or changed. The tool:
   - refuses a target repository that does not exist (use `--restore-refs`), and a migrated user's source branch with uncommitted changes;
   - collects the commits behind every copied file and every migrated user's branch head, with all their ancestors;
   - copies the `_lakefs/` files the target does not have, and never overwrites one it has;
   - writes each missing commit under its own id, parents first (lakeFS recomputes the id from the commit's content and parents and refuses a mismatch, so the ids are those of v0.4);
   - creates each migrated user's branch, under the v0.5 user id, at the source head. A branch of that name already at another commit is refused, never moved.

   Re-running it changes nothing. `CreateCommitRecord` is marked `internal` in lakeFS's API (checked on 1.65.2). The same known limitation applies: the ranges copied carry other users' paths and file names.
3. **Tables:** `commit_history` (owner `branch`, composite key) and `audit_log` move with `--stores postgres`, under the same row rules. lakeFS's own kv tables are recreated by the restore, and `filemeta` is SeaweedFS's filer store; neither is copied as a table.

Checked on lakeFS 1.65: after dump, partial copy and restore, both commits of a test repository kept their ids, copied files read back at their old commit ids, and a file left out answered 410.

**Known limitation:** the restored history keeps the paths and file names of files that were not copied, including erased users', as v0.4's does (GDPR inventory `lakefs_metadata`). Their contents are not copied.

## Temporal facts

`TemporalFact` records are copied as they are. Facts written on v0.4 hold their dates as the extractor's strings (`"2011"`, `"null"`). v0.5's TKG time window needs the canonical form, so after the final pass, run Module 25's own backfill on v0.5 ([README](../README.md#procedure) step 10). It is checkpointed and safe to re-run, and `--dry-run` only counts.

The backfill keeps each original string in `time_start_raw` / `time_end_raw` and rewrites the derived date properties. This tool therefore compares a `TemporalFact` by its original dates and leaves the derived ones out:

- A later `run --resync` does not write the v0.4 strings back over a normalised fact; it counts as `unchanged`.
- `reconcile` still matches after the backfill. A change to anything else in the fact, or to its original dates, is still reported.

Order: final pass → reconcile → backfill → reconcile. If a resync is needed after the backfill, run the backfill again for any facts that were new in that resync.

## Re-runs and safety

A failed run is resumed by running it again, and a repeated run duplicates nothing:

- Records are written by their unique key with `UPSERT`. A page that is already identical in the target is not written again.
- Each edge the tool creates is recorded in a `MigrationEdge` row, written in the same transaction as the edge, so an edge is never created twice.
- PostgreSQL rows are recorded in `raptor_migration.ledger` (one per target database), in the same transaction as the row.

### Safety stops

- A target database that already holds data the tool did not write is refused.
- So is a target filled from another source user. The `MigrationLedger` claim records the source user (as a SHA-256, never the raw id), tool version, run and times.
- An empty target is claimed atomically, so of two runs started on the same new target only one copies into it; the other stops. ArcadeDB uses an insert on the claim's unique key; MemVID uses a hard link that creates `.migration-ledger.json` only if it does not exist.
- `run` holds an exclusive lock on `<report-dir>/.run.lock` for its whole duration, so a second run from the same report directory (a retry while the first is still going) is refused. The lock goes away with the process, a crash included. Runs from different report directories or hosts are not serialised: do not start them on the same users.
- A PostgreSQL row whose key already exists in the target but is not in the ledger is reported as a conflict and never overwritten.

### After cutover

After cutover the target is the system of record, so a completed user is skipped unless you pass `--resync`. `--resync` puts back source values for records users have since changed. It does not re-create edges that were deleted after migration, because their `MigrationEdge` row remains: a group moved by a merge, for example, stays moved.

### Bookkeeping

`MigrationLedger`, `MigrationEdge` and `raptor_migration.ledger` are the migration's provenance. Nothing in v0.5 reads them. They are registered in the platform's GDPR data inventory (`migration_*`). Keep them until the migration is accepted, then remove them:

- in each migrated ArcadeDB database: `DROP TYPE MigrationEdge IF EXISTS UNSAFE` and `DROP TYPE MigrationLedger IF EXISTS UNSAFE`;
- in the target `privacy_compliance` and `personal_db` databases: `DROP SCHEMA raptor_migration CASCADE`.

After that, a re-run no longer recognises the migrated data and stops at "already holds data this migration did not write".

## Logs and reports

**Logs** go to stderr and to `<report-dir>/<run_id>.log.jsonl`, one JSON object per line. They can go to Loki safely, because they never contain:

- credentials;
- record content: a field named like content is redacted, and credentials inside URLs are masked;
- raw user ids: users appear as `u:<sha256 prefix>`.

**The report** is `<report-dir>/<run_id>.<dry_run|run|reconcile>.json`. It holds real user ids (so unresolved users can be fixed), counts, exclusion reasons and per-type sha256 digests, and no record content. Keep it with the operator.

## Rehearsal

[`app/rehearsal.py`](../app/rehearsal.py) builds a scrubbed synthetic dataset in the shape of v0.4. It covers every case above, including hostile strings (quotes, `;`, `COMMIT`, CJK, emoji). It can only create new databases and realms, and refuses anything else:

- ArcadeDB `user_rh<tag>_*`;
- PostgreSQL `privacy_compliance`, `personal_db` and `benchmark` (from `03-database`'s init SQL) and `guardrails` (Module 23's own startup DDL), each as `_rh<tag>src` / `dst`;
- a bucket `rh<tag>` with lakeFS repositories `rh<tag>-src` / `rh<tag>-dst`, and `asset_management_rh<tag>src` / `dst`;
- Redis keys `memory:*rh<tag>-*` in databases 3 (source) and 4 (target), and Module 26 user directories under the test's temporary directory;
- a Keycloak realm `rh<tag>` (roles, a client with a role, a group, `ADMIN_EDIT`), plus a kc.sh-style export of the rehearsal accounts with real pbkdf2-sha512 password hashes, so the tests sign in with the migrated passwords.

The integration tests run the whole procedure on it: dry run, run, reconcile, re-run, an interrupted run, a tampered target, a target already holding data, a partial run, the logs, users left out by decision, the v0.5 temporal backfill across a resync, and the Keycloak step (sign-in with the migrated password, no role created, attribute loss refused, existing accounts not overwritten without `--keycloak-overwrite-existing`). Run them against a rehearsal environment, never production:

```bash
MIGRATION_IT_ARCADEDB_URL=http://127.0.0.1:12490 MIGRATION_IT_ARCADEDB_PASSWORD=... \
MIGRATION_IT_PERSONAL_DB_URL=http://127.0.0.1:19025 \
MIGRATION_IT_PG_HOST=127.0.0.1 MIGRATION_IT_PG_PORT=15433 MIGRATION_IT_PG_PASSWORD=... \
MIGRATION_IT_KEYCLOAK_URL=http://127.0.0.1:18089 MIGRATION_IT_KEYCLOAK_ADMIN_USER=... MIGRATION_IT_KEYCLOAK_ADMIN_PASSWORD=... \
MIGRATION_IT_REDIS_URL=redis://127.0.0.1:16390 \
MIGRATION_IT_LAKEFS_URL=http://127.0.0.1:18001 MIGRATION_IT_LAKEFS_ACCESS_KEY=... MIGRATION_IT_LAKEFS_SECRET_KEY=... \
MIGRATION_IT_S3_URL=http://127.0.0.1:18333 MIGRATION_IT_S3_ACCESS_KEY=... MIGRATION_IT_S3_SECRET_KEY=... \
python -m pytest tests/integration
```

- Without the first three variables the integration tests skip. The Keycloak, MemVID and Module 04 tests also need `MIGRATION_IT_KEYCLOAK_*`, `MIGRATION_IT_REDIS_URL` and `MIGRATION_IT_LAKEFS_*` / `MIGRATION_IT_S3_*`.
- With `MIGRATION_IT_BACKFILL=<python>:<Module 25 directory>` the backfill test runs Module 25's real `temporal_backfill`; otherwise it writes what the backfill writes.
- CI runs `tests/unit` only. The Keycloak rules also have unit tests against an in-memory realm.

### On a copy of a v0.4 host

The procedure was also run against a copy of a v0.4 host's stores (Keycloak export, `pg_dump`, ArcadeDB backups, MemVID, Redis RDB and lakeFS objects), restored into throwaway containers, with a v0.5 target. Found and settled there:

- `gdpr_access_log` on v0.4 is an empty placeholder; it is now skipped while empty.
- Two realm-import test accounts have passwords changed on v0.4. With `--keycloak-overwrite-existing`, both kept their ids and took v0.4's credentials, and `reconcile` matched.
- Accounts left out on purpose (test owners, an account deleted from Keycloak) go in the mapping as left out; with them listed, the dry run was ok.
- v0.4 has no date normalisation, so the temporal backfill ([README](../README.md#procedure) step 10) is required.
- v0.4's `benchmark_schemas` has no `owner_id` (an init SQL file that never ran there). The tool no longer plans an owner column the source does not have, which had made `reconcile` report every row as changed.
- An Entity's key is its name, so two users who both mention the same name each have an Entity with that key. The tenant-isolation spot check now counts a record as found elsewhere only when the key *and* the content match.
- The full procedure ran end to end: dry run, run, `--restore-refs` (head commit matched, and old version ids read back on the target), reconcile, the real temporal backfill and reconcile again. Every store matched.

## Limits

- **Source frozen for the final pass:** the final pass and `reconcile` assume a source frozen for writes. Records deleted in v0.4 after an earlier pass are not deleted from the target; `reconcile` reports them as `unexpected_in_target`.
- **Unknown ArcadeDB types:** a type found in a user database that is not in the registry (`KEYS` / `EDGES` in `app/personal_db.py`) stops that user until someone classifies it.
- **Large edge types:** edge types are paged by `@rid`, and each page sorts the type. Very large edge types (millions of rows) need a larger `--batch`.
## All options

`run` and `reconcile`:

| Option | Meaning |
|---|---|
| `--mapping FILE` | The identity mapping (required). |
| `--stores ...` | Any of `keycloak objects personal_db postgres memvid`. Default `personal_db postgres`. `keycloak` also needs `--keycloak-export`, `memvid` its roots and Redis, `objects` lakeFS and S3. |
| `--users ID...` | A pilot or a resume for some users only. Reads only those users' rows and files (and ownerless rows). The others are left for a later run, which is not a failure. |
| `--keycloak-export PATH` | A `kc.sh export` of the v0.4 realm (a file, or a directory of them). `--keycloak-realm` defaults to `dhtsolution`. |
| `--keycloak-overwrite-existing` | Replace a target account with the same id and username by the v0.4 one. Used for this migration; see [Keycloak accounts](#keycloak-accounts). |
| `--keycloak-drop-attribute NAME` | An account attribute the target realm may drop (repeatable; reported per user). |
| `--allow-restricted` | Also move personal data of users under a GDPR Art. 18 restriction. |
| `--memvid-retention-zero-expires` | Confirm a 0-day `memvid_sessions` policy (see [MemVID memory](#memvid-memory)). |
| `--batch N` | Records per page (default 200). |
| `--report-dir DIR` | Where reports and logs go (default `reports`). |
| `--source-db-prefix P` | Which source ArcadeDB databases are user data (default `user_`). |

`run` only: `--dry-run`; `--resync` (apply the source again to users already completed, see [After cutover](#after-cutover)); `--restore-refs` (with `objects`: restore the lakeFS history, once, in the freeze) or `--graft-refs` (with `objects`: write it into a v0.5 repository already in use, see [Module 04 files](#module-04-files)); `--memvid-overwrite-existing` (move v0.5's own files in a target user directory aside, see [MemVID memory](#memvid-memory)).

`reconcile` only: `--sample N` (access spot checks per type and rows per table, default 3) and `--sample-databases N` (other tenants each sample is checked against, default 3).

## Measure and config-diff

`measure` results fill the inventory's `volume` fields and size the cutover window (lakeFS `data_bytes` dominates); the inventory's `downtime` fields say what to freeze.

`measure` counts, read-only:

- ArcadeDB records per type;
- PostgreSQL rows and database sizes;
- when their settings are given: MemVID files and bytes, lakeFS objects and bytes, and `commit_history` by status;
- with `--keycloak-export`: the accounts in the export.

`config-diff a.env b.env` compares two `.env` files by key name and never prints values. A secret that is equal on both sides is listed under `secrets_reused`. A secret is a key named like a credential (the names the logs redact, plus `*_KEY` and `PRIVATE`), or a value that is a URL with a password in it.
