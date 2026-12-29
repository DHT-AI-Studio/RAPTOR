# restore-verify

Proves a backup restores into a **healthy** system, and measures the **RTO**. It turns a manual
disaster-recovery rehearsal (`psql` by hand, a sentinel row created by hand) into a re-runnable
tool.

**It orchestrates [`build.py`](../../modules/build.py); it never reimplements it.** The
restore leg shells out to `build.py --restore`, the backup leg to `build.py --backup`. What
this tool adds is only:

1. an **isolated-host guard** (refuses to run unless told the host is a sandbox),
2. **five verifications**, plus an asset-file read-back,
3. a **timed JSON report**: `rto_seconds` (restore start → verify done, the RTO — in a
   real recovery the backup already exists) and `total_seconds` (the whole rehearsal), plus
   `backups_used` (each archive the restore read, with its age) and `rpo_seconds` (the oldest
   one's age at the restore start, the RPO).

## Run

Run as root (or with NOPASSWD sudo) when 01 is restored: build.py restarts it with `sudo`, and
runs without a terminal to prompt on — the restore is refused up front otherwise.

Before the first `all` on a host, recreate its backup sidecars so each records its archive's
checksum; an archive with none that is under 300 s old is refused by the restore.

On an isolated host (sandbox or throwaway VM — **never** the live v0.4/v0.5):

```bash
python restore_verify.py all --restore-key ~/backup-key.txt --i-am-on-an-isolated-host
```

A pass needs at least one data check (not service health alone), and the baseline must pair with
the restored archives: taken before each was written and at most `RESTORE_VERIFY_BASELINE_MAX_GAP`
seconds (default 21600) before the newest -- a baseline from another cycle fails `baseline_pairing`.
A check runs only when every module it reads was restored (identity_boundaries 06 — its tenant
isolation half only with 24 —, indexes 24 — its Redis half only with 02 —, privacy_audit 03, sample_audio 03+01, asset_files 03+01); otherwise it is reported skipped, never passed. A
standalone `verify` reads the restored set from `restored-modules.json` in the report dir, written by
a successful `restore`; with none, every baseline-relative check skips.

| phase | does |
|---|---|
| `baseline` | record counts/digests/realm-UUID from the live source store — the comparison reference, persisted in `--report-dir` for a later `verify` |
| `backup-set` | trigger a fresh write-freeze-coordinated backup (`build.py --backup`) |
| `check-archive` | checksum + full decrypt/read of each newest archive (`build.py --check-backups`), nothing restored |
| `restore` | `build.py --restore --check-first`: picks each module's newest archive once, checks all of them, then restores exactly those; one that fails restores nothing, so the stores stay untouched |
| `verify` | re-run the five checks against the restored stack, reusing the persisted baseline |
| `all` | baseline → backup-set → restore (with its check) → verify |

Omit `-m` to act on every configured module (`01 02 03 06 24`; `04`/`26` are covered via
`01`'s NFS backup). The report lands in `--report-dir` (default `./reports`).

`all` keeps module 13's write-freeze on from the baseline through the backup (the same
`NFS_BACKUP_GATEWAY_URL` / `_INTERNAL_TOKEN` `build.py --backup` uses; the report records
`baseline_frozen`). The freeze covers `/asset` and `/memory` only: stop ingestion workers and
module 33 (its retention engine deletes rows on a schedule) for the run, or a write between
baseline and backup shows as a count / digest difference on a faithful restore.

Before `all`, also:

- pause scheduled backups (the sidecars' cron, 01's `NFS_BACKUP_CRON`): one landing between the
  backup and the restore is the newest archive, and the restore would use it instead of this run's;
- keep 01's own freeze-archive from running: it lifts the freeze when it finishes, mid-baseline;
- let an interrupted run finish its cleanup -- a SIGTERM during the restore can leave the freeze
  restored with 02 in place until its TTL (default 600 s) runs out.

The tool verifies the restore; it does not re-apply erasures. A restore brings back users erased
after the backup was taken — before the restored stack serves anyone, follow
[After any restore: re-apply erasures](#after-any-restore-re-apply-erasures). Restore `01` and `03` from the same backup set: 04's files are on 01, their
lakeFS metadata in 03.

## The five verifications

1. **service health** — the restored gateway's readiness probe answers ok for its dependencies
   (module 13's keycloak/redis/kafka check; #591's liveness/readiness split is the template).
2. **identity boundaries** — the restored realm's UUID and its users (id, username, created) match
   the originals, and tenant isolation holds. The UUID alone cannot tell a freshly bootstrapped realm
   apart: the realm-import file fixes it; user ids are random per creation.
3. **indexes** — per user database, a digest of every vertex type and every graph edge type
   (an edge by its two ends' keys, since a restore may reassign rids), and Redis's persistent
   keys (TTL keys left out, since they expire on their own) round-trip.
4. **privacy/audit data** — consent history, erasure jobs, legal holds and the access log
   are present after restore (`gdpr-data-inventory.yaml` is the checklist).
5. **sample audio assets** — the retention-permitted sample count the baseline held is
   reproduced after restore (retention judged as of the baseline's capture time on both sides), and one real WAV is fetched by its SeaweedFS fid; the check
   skips when retrieval proof is impossible (neither `SEAWEEDFS_FETCH_CONTAINER` nor
   `SEAWEEDFS_MASTER_URL` set, or no
   permitted samples on either side), since a count alone is not proof.

Beyond those five:

6. **asset files** (01 + 03) — the active `commit_history` rows the baseline held come back, and
   each one's primary file reads back through lakeFS (`LAKEFS_URL`, `LAKEFS_ACCESS_KEY`,
   `LAKEFS_SECRET_KEY`) with the md5 03 recorded: 01 holds the bytes, 03 the row and lakeFS's
   refs, so a mismatched pair fails here. Every asset is read in full;
   `RESTORE_VERIFY_ASSET_FILES_MAX=N` reads a fixed sample of N instead. A 5xx or a dropped
   connection is retried with backoff (about 90 s per file): the check starts right after 01's
   restore restarts SeaweedFS. A 404 is not retried; after 3 files in a row fail every retry the
   rest are read once each. A stalled read times out after 60 s without a byte, and the whole
   read-back stops after `RESTORE_VERIFY_ASSET_FILES_BUDGET` seconds (default 3600). Files left are
   reported as `not read` and fail the check as unverified, not as lost: raise the budget, or set
   `RESTORE_VERIFY_ASSET_FILES_MAX` to read a fixed sample. Failures that outlast the retries on a host
   whose NFS clients hang (`nfs: server not responding` in `dmesg`) are not the archive's fault:
   see the loopback-NFS note in the backup/restore doc.

Module 34 stores recordings straight on the SeaweedFS volume servers (master `/dir/assign`,
no filer path), so a recording is reachable only by fid, and the volume urls the master hands
back (`seaweedfs-volumeN:808N`) resolve only on the docker network. On a host run, set
`SEAWEEDFS_FETCH_CONTAINER` to module 34's container (`raptor-realtime-audio-<version>`): the
fetch then runs inside it with its own `RT_SEAWEEDFS_MASTER` and reports the byte count only.
`SEAWEEDFS_MASTER_URL` alone works only for a run that is itself on that network.

A baseline leg that cannot be reached is recorded and its check skips itself — one unreachable
store never kills the run before the report and the RTO number exist. The baseline is captured
**before** the backup's write freeze, so run on a quiescent host: a write landing between the
two would compare a newer baseline against an older restore and fail on intact data.

`detail` fields hold counts/UUIDs/statuses only — never record content or credentials, the
same convention as the migration tool's logs.

## Code layout

| File | Answers |
|---|---|
| `restore_verify.py` | the command line and the order: baseline → backup-set → restore → verify → report |
| `app/settings.py` | the isolation guard, endpoints, and the release-specific lists: modules, GDPR tables, ArcadeDB types |
| `app/snapshot.py` | the baseline: what is recorded before the restore, saved for a later verify |
| `app/probes.py` | the read-only query against each store |
| `app/hashing.py` | record hashes, digests and the baseline-vs-restored comparisons (pure) |
| `app/checks.py` | the verifications and the verify phase |
| `app/build_steps.py` | build.py backup / restore, and the write freeze |
| `app/reporting.py` | the report, phase timings and the RTO |

## Isolation guard

`restore` wipes and reloads containers **on the host it runs on**. The tool refuses to run
without `--i-am-on-an-isolated-host`, so a mistyped invocation can never point at a live
deployment. The venue (sandbox vs throwaway VM) is an operator decision; the guard only
forces the operator to state it.

## Disk space

Restoring a 30 GB 01 needs about three times that free on the host (its backup mirror,
its archive, the restore's extraction).

## After any restore: re-apply erasures

A restore brings back whatever its backup held, including the data of every user erased after that
backup was taken: their Keycloak account (06), cache keys (02), ArcadeDB index (24),
`benchmark_runs`/`moderation_flags` rows (03) and files (01). Restoring **03** also rolls back
`privacy_compliance.gdpr_erasure_jobs` and `audit_events`, so those erasures are no longer on
record either, and nothing would erase those users again. Hence one extra step around every
restore. Both endpoints need the `gdpr-admin` realm role; `$T` below is such an admin's access
token and `$GW` the gateway (`http://<host>:<PORT_GATEWAY>/api/0.5`).

**`SINCE`** is when the oldest archive being restored was taken (the timestamp in its file name),
minus a day of margin. Write it as UTC ISO 8601 with a `Z` (`2026-01-01T00:00:00Z`).

1. **Before restoring** (03 still reachable): export the ledger of the erasures completed since
   then, and keep it until step 3 is done. It lists erased users' ids: store it like the backups
   and delete it afterwards.

   ```bash
   curl -sf -H "Authorization: Bearer $T" "$GW/gdpr/admin/erasure/ledger?since=$SINCE" > erasure-ledger.json
   ```

2. Restore (`./deploy.sh --restore -m ...`).

3. **After restoring**, with 33, 13 and every restored module running again:

   - 03 was restored: send the exported ledger. The job rows the restore lost are put back, then
     each user gets a new erasure job. At most 1000 entries per request; split a larger ledger
     (`jq '{erasures: .erasures[0:1000]}'`, then `[1000:2000]`, ...).

     ```bash
     jq '{erasures: .erasures}' erasure-ledger.json \
       | curl -sf -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" \
              --data-binary @- "$GW/gdpr/admin/erasure/reapply"
     ```

   - 03 was not restored (e.g. only 06 or 24): step 1 is optional; the jobs still in the database
     are enough.

     ```bash
     curl -sf -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" \
          -d "{\"since\": \"$SINCE\"}" "$GW/gdpr/admin/erasure/reapply"
     ```

   The answer (202) lists `records_restored`, the new `jobs` (run one at a time in the background)
   and `skipped` users: `erasure_running` (that job erases them anyway) or `legal_hold` (the hold
   forbids it; its expiry runs the deferred erasure). Follow the jobs with
   `GET $GW/gdpr/jobs?status=partial_failure` and retry any that fail.

**Known gap**: if 03 is lost outright (nothing to export in step 1), the erasures completed between
its last backup and the loss are gone from the record, and step 3 cannot find them. Step 3 also
re-applies erasures only: data a user removed by withdrawing consent (memory, benchmark runs and
schemas, face data, voice-clone embeddings) comes back with a restore and stays.
`GD_BACKUP_RETENTION_DAYS` (Module 33) must equal the longest `*_BACKUP_RETENTION_DAYS`: every
completed erasure's `evidence.backup_expiry_date` is computed from it.
