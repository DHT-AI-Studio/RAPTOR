# Data migration tool (v0.4 → v0.5)

A one-shot tool that moves approved data from a v0.4 host to a v0.5 host, keeping ownership, consent and audit records intact. It is not a service or a platform module.

This file is the operator's guide. What moves, what is left out and why, store by store, is in [DETAILS.md](docs/DETAILS.md). Step-by-step commands for a v0.4 and a v0.5 host on different machines: [RUNBOOK.md](docs/RUNBOOK.md).

| Command | What it does |
|---|---|
| `inventory` | Checks and prints [`inventory.yaml`](inventory.yaml), the classification of every v0.4 store. |
| `measure` | Counts what the v0.4 stores hold, read-only (counts and sizes, no ids). |
| `keycloak-mapping <export>` | Drafts the identity mapping from a Keycloak export, for review. |
| `run --dry-run` | Plans the migration and writes nothing. |
| `run` | Migrates. Idempotent: re-run it to resume or to pick up changes. |
| `reconcile` | Compares source and target: counts, checksums and tenant-isolation spot checks. |
| `config-diff a.env b.env` | Compares two `.env` files by key name, never printing values. |

## Procedure

1. **Rehearse** (see [Rehearsal](#rehearsal)).
2. **Measure** the v0.4 stores: `measure`, plus `--keycloak-export` once there is an export.
3. **Write the mapping** (see [Mapping](#mapping)) and have it approved: it decides who sees what.
4. **Dry run.** In the report, check `unresolved_databases`, `unresolved_directories`, `stopped_users`, `excluded_by_decision`, every `excluded` count, and `prohibited` / `blocked` users. Fix the mapping until nothing is unresolved.
5. **Pilot:** `run --users <a few>`, then `reconcile --users <same>`.
6. **Bulk copy while v0.4 is live:** `run --stores objects` (the largest part, so start early), then `run`. Both can be repeated.
7. **Freeze writes on v0.4:** logins, the Module 25 consumer and identity API, Module 33's consent and erasure endpoints, and uploads. Drain Kafka.
8. **Final pass:**
   1. Export Keycloak ([how](docs/DETAILS.md#exporting-v04s-accounts)), then `run --stores keycloak --keycloak-export ... --keycloak-overwrite-existing`. Accounts go first.
   2. `run --stores objects --restore-refs`.
   3. `run --resync`, and `run --stores memvid --resync` as uid 10026.
9. **Reconcile:** `reconcile`, plus `--stores keycloak ...`, `--stores objects` and `--stores memvid`. All must exit 0. Keep the reports; delete the Keycloak export.
10. **Normalise temporal facts on v0.5:** `python -m app.services.temporal_backfill --all` in the v0.5 Module 25 container, then `reconcile` again ([why](docs/DETAILS.md#temporal-facts)).
11. **Cut over** to v0.5. Keep v0.4 read-only until the migration is accepted, then [remove the bookkeeping](docs/DETAILS.md#bookkeeping).

## Running it

```bash
docker build -t raptor/data-migration:<RAPTOR_VERSION> .
docker run --rm --user "$(id -u):$(id -g)" --env-file migration.env \
  -v "$PWD/mapping.csv:/work/mapping.csv:ro" -v "$PWD/reports:/work/reports" \
  raptor/data-migration:<RAPTOR_VERSION> run --mapping /work/mapping.csv --dry-run
```

Add `--network <docker network>` when the stores are reached by container name. From a repo checkout, `python -m app ...` in this directory works the same way. MemVID runs as uid 10026 with both volumes mounted ([details](docs/DETAILS.md#memvid-memory)).

### Settings

Connection settings come from the environment only, never the command line. Keep the env file out of git, mode 600.

```bash
SRC_ARCADEDB_URL=http://<v0.4 host>:2480      SRC_ARCADEDB_USER=root   SRC_ARCADEDB_PASSWORD=...
SRC_PG_HOST=<v0.4 host>   SRC_PG_PORT=5432    SRC_PG_USER=raptor       SRC_PG_PASSWORD=...
DST_ARCADEDB_URL=http://<v0.5 host>:2480      DST_ARCADEDB_USER=root   DST_ARCADEDB_PASSWORD=...
DST_PERSONAL_DB_URL=http://<v0.5 Module 25>:8025     # creates each target database with v0.5's schema
DST_PG_HOST=<v0.5 host>   DST_PG_PORT=5432    DST_PG_USER=raptor       DST_PG_PASSWORD=...
# --stores keycloak (a master-realm admin):
DST_KEYCLOAK_URL=http://<v0.5 Keycloak>:8080  DST_KEYCLOAK_REALM=dhtsolution
DST_KEYCLOAK_ADMIN_USER=...                   DST_KEYCLOAK_ADMIN_PASSWORD=...
# --stores memvid:
SRC_MEMVID_ROOT=/memvid-src   DST_MEMVID_ROOT=/memvid-dst
SRC_REDIS_URL=redis://:...@<v0.4 host>:6379/0   DST_REDIS_URL=redis://:...@<v0.5 host>:6379/0
# --stores objects (Module 04):
SRC_LAKEFS_URL=http://<v0.4 lakeFS>:8000      SRC_LAKEFS_ACCESS_KEY=...  SRC_LAKEFS_SECRET_KEY=...
SRC_S3_URL=http://<v0.4 SeaweedFS S3>:8333    SRC_S3_ACCESS_KEY=...      SRC_S3_SECRET_KEY=...
DST_LAKEFS_URL=http://<v0.5 lakeFS>:8000      DST_LAKEFS_ACCESS_KEY=...  DST_LAKEFS_SECRET_KEY=...
DST_S3_URL=http://<v0.5 SeaweedFS S3>:8333    DST_S3_ACCESS_KEY=...      DST_S3_SECRET_KEY=...
# optional: SRC/DST_LAKEFS_REPOSITORY (asset-management), DST_LAKEFS_NAMESPACE (the source's),
#           MIGRATION_HTTP_TIMEOUT (120 s), MIGRATION_LAKEFS_TASK_TIMEOUT (1800 s, one lakeFS dump/restore),
#           SRC/DST_PG_DB_SUFFIX (rehearsal only)
```

Write one `NAME=value` per line in the real file; they are grouped here only to save space.

### Options

| Option | Meaning |
|---|---|
| `--mapping FILE` | The identity mapping (required). |
| `--stores ...` | Any of `keycloak objects personal_db postgres memvid` (default `personal_db postgres`). |
| `--users ID...` | Only these users: a pilot or a resume. |
| `--keycloak-export PATH` | The `kc.sh export` of the v0.4 realm (needed for `--stores keycloak`). |
| `--keycloak-overwrite-existing` | Let v0.4's account win over a v0.5 seeded account with the same id and username. Used for this migration. |
| `--resync` | (`run`) Apply the source again to users already completed. |
| `--restore-refs` | (`run`, with `objects`) Restore the lakeFS history, once, in the freeze. |
| `--graft-refs` | (`run`, with `objects`) Instead of `--restore-refs`, when the v0.5 repository is already in use: write the migrated users' history into it, keeping commit ids ([details](docs/DETAILS.md#module-04-files)). |
| `--dry-run` | (`run`) Plan only. |

Less common options are listed in `--help` and explained in [DETAILS.md](docs/DETAILS.md): `--allow-restricted`, `--keycloak-drop-attribute`, `--memvid-retention-zero-expires`, `--memvid-overwrite-existing`, `--batch`, `--report-dir`, `--source-db-prefix`, and `reconcile --sample` / `--sample-databases`.

Exit codes: **0** everything went through; **2** something was stopped, unresolved, mismatched or failed (see the report); **1** usage, mapping or connection error.

## Mapping

A CSV of v0.4 user → v0.5 user, written and approved before the run. `keycloak-mapping` drafts it with every account keeping its id. To leave a user out on purpose, give an empty target and a note:

```csv
source_user_id,target_user_id,note
<v0.4 sub>,<v0.5 sub>,
my-test,,test data
```

A user with data who is not in the file stops a full run. The file is refused if it could broaden access, for example two users mapped to one. Full rules: [DETAILS.md](docs/DETAILS.md#identity-mapping).

## Output

- **Report:** `<report-dir>/<run_id>.<dry_run|run|reconcile>.json`. It holds counts, exclusion reasons, checksums and real user ids (so problems can be fixed), and no record content. Keep it with the operator.
- **Log:** stderr and `<report-dir>/<run_id>.log.jsonl`. It holds no credentials, content or raw user ids, so it is safe for Loki.

## Rehearsal

Run the integration tests against a rehearsal environment, never production. They build a scrubbed synthetic v0.4 dataset in new `rh<tag>` databases, buckets and realms, and run the whole procedure on it:

```bash
MIGRATION_IT_ARCADEDB_URL=... MIGRATION_IT_ARCADEDB_PASSWORD=... MIGRATION_IT_PERSONAL_DB_URL=... \
MIGRATION_IT_PG_HOST=... MIGRATION_IT_PG_PORT=... MIGRATION_IT_PG_PASSWORD=... \
python -m pytest tests/integration
```

The first three variables are required. Keycloak, Redis and lakeFS/S3 add their own (`MIGRATION_IT_KEYCLOAK_*`, `MIGRATION_IT_REDIS_URL`, `MIGRATION_IT_LAKEFS_*`, `MIGRATION_IT_S3_*`); without them those tests skip. CI runs `tests/unit` only. What the rehearsal covers: [DETAILS.md](docs/DETAILS.md#rehearsal).
