# rollback — v0.5 → v0.4 reverse data conversion

The inverse of the [data-migration](../data-migration/) tool. Converts v0.5 stores back to
v0.4-compatible format so a failed v0.5 cutover can fall back to v0.4. It does not care whether
a v0.4 is still running: with one it reverses into the live stores, without one it provisions a
fresh v0.4 and reverses all of v0.5's mapped data into it.

The forward move stays with [data-migration](../data-migration/). *When* and *how* to use this is
the [runbook](docs/RUNBOOK.md) (the rules it applies, with diagrams: [FLOW.md](docs/FLOW.md)); *what* is
reversible is [REVERSIBILITY.md](docs/REVERSIBILITY.md).

## What it does, per store

| Store | Action |
|---|---|
| **03 PostgreSQL / 25 ArcadeDB** | **Reverse the migration's transforms** — database name, owner column mapped back, `event_id` recomputed for the v0.4 owner, serial ids dropped (v0.4 assigns its own); the forward tool's per-row decisions are mirrored (rows of destroyed / expired assets stay out of `commit_history`; a `benchmark_runs` row is reversed only when the schema it points at is). On ArcadeDB a backfilled TemporalFact's dates are restored from `time_start_raw` / `time_end_raw` — a fact the backfill never reached keeps its own dates — and the v0.5-era temporal props (canonical dates, `timeline_id`, TemporalFact v2, `ref_terms`) dropped. Known pitfalls: serial ids were reassigned (originals not kept), actor columns outside the mapping dangle. |
| **v0.5-only schema** | **Orphan** — v0.5-only tables / types / props (GDPR records, `moderation_flags`, `TemporalJob` / `SourceExpiry`, temporal-v2 props) have no v0.4 target. The tool skips them; it does **not** delete them from the live store, and never touches the backup. |
| **keycloak 06 / lakeFS 04 / memvid 26** | **Replay** as-is — ids / commit-ids / bytes were preserved, so no transform to undo. Into a live v0.4: an account changed on v0.5 overwrites its v0.4 self; lakeFS main and each user's branch are grafted (missing commits under their own ids, branches created or fast-forwarded; a diverged branch stops the leg); a session grown on v0.5 replaces its v0.4 file, which is kept beside it as `.<name>.v04-before-rollback`. Every v0.4 account that is erased, awaiting erasure, restricted or absent on v0.5 is kept but disabled and logged out (service accounts excepted), and so are the MCP agent clients it registered (`DST_MCP_REDIS_URL`). |

**Every store is verified**, including the replayed ones: a round-trip check confirms the data
that landed is complete and correct — "copied" is not assumed to mean "correct". Data v0.4 holds
**beyond** the plan (an unexpected type, an edge a user deleted in v0.5) is reported in the
check's detail, never failed on: the tool does not delete from a running v0.4, so no re-run could
clear it. A store whose v0.4 target is not configured is **skipped** with the missing variable
named — a non-dry run never reports rows it did not write.

## Hard constraints

- **The v0.5 backup is never read-modified or deleted.** The tool may write to / remove from the
  *live* store; the backup is the safety net that makes an irreversible live-store change recoverable.
- Orphaned v0.5-era data stays in v0.5 (orphaned, not destroyed) — consistent with the runbook.

## Status

**Specific to v0.5 → v0.4.** All five stores
are implemented; the pure logic — the round-trip checks, the GDPR filtering, the reverse transforms
— is unit-tested, and the whole flow has been rehearsed against real stores on isolated hosts, with
v0.4 on the same host as v0.5 and on another one, including writes made on v0.5 after a first
copy. Rehearse on your own pair of hosts before relying on it (runbook §8). For a later release,
the runbook's §10 lists what to rewrite and what to reuse.

## Code layout

Each file answers one question, so a later release's rollback changes only the files whose answer
changed.

| File | Answers |
|---|---|
| `rollback.py` | the command line and the order: inputs → GDPR lists → each store → report and exit code |
| `app/rules.py` | the rules: per user (`decide`, `disable_reason`) and every manual list; the reference is [FLOW.md](docs/FLOW.md) |
| `app/subjects.py` | what the source release records: GDPR state, personal-DB deletes |
| `app/legs.py` | per store: which endpoints it opens, which module it runs, which lists it returns |
| `app/reverse_postgres.py`, `app/reverse_personal_db.py` | the transforms to undo, table by table / type by type (specs at the top) |
| `app/replay_keycloak.py`, `app/replay_objects.py`, `app/replay_memvid.py` | stores copied as they are, and how a clash with the target is settled |
| `app/pace.py` | the 04 copy's rate cap and memory-pressure pause |
| `scripts/v05-freeze-export.sh` | on the v0.5 host: freeze its writes, export the Keycloak realm and the MemVID tree for the v0.4 host (runbook §3.3–3.4) |
| `scripts/dirty-cap.sh`, `scripts/run-26-in-container.sh` | the v0.4 host's dirty-page cap for the 04 leg; the 26 leg as Module 26's uid when its MemVID is a docker volume (runbook §3.4) |
| `app/scope.py`, `app/config.py`, `app/mapping.py`, `app/verify.py` | databases in scope, endpoints, the id mapping, the read-back checks |

## Usage

Endpoints come from the environment only, never the command line (same convention as
data-migration). **Direction is reversed from data-migration**: `SRC_*` is the v0.5 host (read),
`DST_*` is the v0.4 host (write). Never share an env file between the two tools. A missing v0.4 user
database is provisioned through v0.4 Module 25's `/internal/db/init` (`DST_PERSONAL_DB_URL`). A
missing v0.4 lakeFS repository is created at `DST_LAKEFS_NAMESPACE` — inheriting the v0.5 namespace is
refused, because on shared storage it would place both repositories on one namespace. The repository a
running v0.4 Module 04 created is grafted onto instead (leave `DST_LAKEFS_NAMESPACE` unset).

```bash
python rollback.py all      --mapping <csv> --i-am-on-an-isolated-host    # reverse + replay; verify as each store lands
python rollback.py reverse  -m 03 --dry-run --mapping <csv> --i-am-on-an-isolated-host  # plan + verify-readiness only
python rollback.py replay   -m 06 --keycloak-export <dir> --mapping <csv> --i-am-on-an-isolated-host  # the 06 accounts
python rollback.py all      --keycloak-export <dir> --identity-mapping --i-am-on-an-isolated-host  # fresh v0.4, no CSV
```

Phases: `all` (24 03 06 04 26) / `reverse` (24 03) / `replay` (06 04 26); `-m` narrows within a
phase. The 26 leg runs only as Module 26's uid 10026, so it is run on its own (`replay -m 26`, as that
uid) after `all -m 24,03,06,04` (runbook §3.4). The per-user ArcadeDB store is owned by module 25 (personal-db-service) but the tool selects
it with `-m 24` -- 24 is the operational module (arcadedb-server, the data host build.py backs up
and freezes), 25 the schema owner. `--mapping` is the same identity CSV the forward move used and
approved. With no such file, `--identity-mapping` maps every user in `--keycloak-export` (and every v0.5 GDPR
subject) onto its own id — right for a v0.4 provisioned from this v0.5. It is refused when v0.4's
Keycloak or ArcadeDB already holds someone v0.5 does not, or v0.5's ArcadeDB has a user database of
nobody mapped; owners in PostgreSQL, lakeFS and MemVID are not checked (data of an unmapped owner is not
rolled back: PostgreSQL / lakeFS count it as excluded, MemVID does not list it). The run writes the mapping it used to `<run_id>.identity-mapping.txt`: give that file
(readable by uid 10026) as `--mapping` to the separate 26 run. `--dry-run` plans and writes nothing (it reads both sides). `--allow-restricted` also rolls back Art. 18-restricted users. A file v0.5 itself cannot serve (a `commit_history` row with no lakeFS entry, or an entry whose object its storage lost -- lakeFS answers 410) stops the 04 leg before any object moves and fails the dry run; `--accept-missing-in-source` rolls back without them, listed in `<run_id>.missing-in-source-on-v05.txt` (`no-entry` / `no-object`), unreadable on v0.4 as on v0.5. A v0.5-erased user who maps back is listed in `<run_id>.erasure-reruns.txt` (mode 600) for re-running the erasure on v0.4, a deferred / unconfirmed erasure in `<run_id>.erasures-awaiting.txt` for re-submitting later (runbook §3.5a), and a v0.5 consent withdrawal in `<run_id>.consent-withdrawals.txt` — written by the dry run too, cleared on v0.4 before the real run (runbook §3.4); a store whose withdrawal v0.5 has not finished is held back. The "deleted on v0.5" lists (runbook §3.5b) are written from v0.5's own records (audit logs, soft-delete / expiry / moderation state); the dry run exits 1 on what the real run would fail on. The GDPR state
is read from v0.5's `privacy_compliance` — fail closed: if it cannot be read, nothing runs.

The 04 copy is paced. `ROLLBACK_OBJECT_CONCURRENCY` (default 4) files at once, at most
`ROLLBACK_OBJECT_MBPS` MB/s in all (default `0`: no cap). Before each file, and every 64 MB within
one, it pauses while this host's memory PSI (`some avg10`) is at or over `ROLLBACK_GUARD_MEMORY_PSI`
(default 10) or Dirty + Writeback + NFS_Unstable is at or over `ROLLBACK_GUARD_DIRTY_MB` (default
192, under the runbook's 256 MB `vm.dirty_bytes`); without PSI it checks the dirty pages alone. One pressure spell past `ROLLBACK_GUARD_MAX_PAUSE`
seconds (default 600) stops every copy and fails the leg; a re-run copies only what is missing. A file
paused mid-way resumes from a ranged GET, so no source connection is held open through the pause.
`ROLLBACK_PRESSURE_GUARD=0` turns the check off. While pacing is on, a file over 16 MB is uploaded in
16 MB parts as it is read, one part in memory (its ETag is then not its MD5; the `md5` metadata marks the copy). It reads
the local `/proc`, so it guards the target only when run on the v0.4 host (runbook §3.4); the
report's `pace` records the cap, the guard, the time paused and why it stopped.
