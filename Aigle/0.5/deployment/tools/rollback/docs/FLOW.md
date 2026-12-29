# Rollback flow: v0.5 → v0.4

The end-to-end rollback, with the rules the [rollback tool](../README.md) applies. The step-by-step
commands are in the [runbook](RUNBOOK.md).

The target v0.4 is either the original v0.4 (its pre-cutover data still there) or a fresh one. Both
take the same flow; on a fresh v0.4 the "only v0.4 has it" case is simply empty.

## 1. Overall flow

```mermaid
flowchart TD
    A([v0.5 incident]) --> B{Rollback decided?<br/>owner + agreed trigger,<br/>decision recorded}
    B -- no --> FF([Fix forward on v0.5])
    B -- yes --> C[Announce the maintenance window]
    C --> D[Back up v0.5<br/>build.py --backup]
    D --> E[Freeze writes on v0.5<br/>gateway read-only, drain Kafka and jobs]
    E --> F[Make v0.4 undoable<br/>fresh: nothing to do<br/>existing: cold copy of its data]
    F --> G[Dry run]
    G --> H{Owner reviewed the report:<br/>counts and lists as expected?}
    H -- no --> X[Fix config / data]
    X --> G
    H -- yes --> I[Real run<br/>24 → 03 → 06 → 04 → 26<br/>disables + logs out GDPR users]
    I --> J{Every store verified,<br/>no failure or conflict?}
    J -- no --> K{Fixable?}
    K -- yes --> R[Undo v0.4<br/>fresh: wipe and redeploy<br/>existing: restore the cold copy]
    R --> G
    K -- no --> Z([Abandon: undo v0.4,<br/>unfreeze v0.5])
    J -- yes --> L[Work every manual list<br/>GDPR actions, recorded deletions,<br/>API keys / MCP credentials]
    L --> M[Smoke test on v0.4<br/>real accounts per store,<br/>disabled accounts refused]
    M --> N{Pass?}
    N -- no --> K
    N -- yes --> O[Switch DNS / gateway to v0.4<br/>open v0.4 for writes]
    O --> P[Watch for 24 h<br/>v0.5 kept frozen for 7 days]
    P --> Q([Post-rollback record])
```

| # | Step | Who | Done when |
|---|---|---|---|
| 1 | Decide: incident against the agreed triggers | release owner | decision and reason recorded |
| 2 | Announce the window | release owner | users told the start and expected length |
| 3 | Back up v0.5 | SRE | `build.py --backup` succeeded |
| 4 | Freeze v0.5 | SRE | gateway rejects writes; Kafka consumer lag 0; no running jobs |
| 5 | Make v0.4 undoable | SRE | fresh v0.4: nothing (undo = wipe its volumes and redeploy); existing v0.4: stopped, every mount `docker inspect` lists archived (below) |
| 6 | Dry run | SRE | report written, exit 0 |
| 7 | Review the dry-run report | release owner | per-store counts and every list read and accepted |
| 8 | Real run | SRE | exit 0: every store re-read and matched, no conflict |
| 9 | Work the manual lists | privacy owner / SRE | every line actioned and ticked |
| 10 | Smoke test | QA | sign-in, files, search, memory, faces, benchmark checked with real accounts; disabled accounts and revoked keys refused |
| 11 | Switch | SRE | DNS / gateway points at v0.4, v0.4 takes writes |
| 12 | Watch | SRE | 24 h without new errors in logs and dashboards |
| 13 | Retire v0.5 | release owner | 7 days after the switch, no return planned |
| 14 | Record | release owner | timeline, counts, lists and issues written down |

v0.4 has no backup tool: `build.py --backup` exists from v0.5 on. Step 5 on an existing
v0.4 is therefore a cold copy of every mount its containers use, listed by `docker inspect` rather
than by hand:

1. Record the mounts of every v0.4 container — named volumes and bind-mounted host paths (module
   01's NFS data directory among them):
   `docker inspect -f '{{range .Mounts}}{{.Type}} {{if .Name}}{{.Name}}{{else}}{{.Source}}{{end}}{{"\n"}}{{end}}' <container>`,
   de-duplicated across containers.
2. Check the total size; model caches (Ollama, Hugging Face) can be left out — they download again.
3. Stop every v0.4 service: a copy of a running database can be half-written.
4. Archive each mount with ownership and modes kept (`tar --numeric-owner -p`; Module 26's files
   must stay uid 10026): a volume through a throwaway container
   (`docker run --rm -v <vol>:/v -v <dest>:/b alpine tar --numeric-owner -cpf /b/<vol>.tar -C /v .`),
   a host path with `sudo tar` directly.
5. Undo = stop v0.4 again and extract each archive back into its mount.

A later rollback to v0.5 uses `build.py --backup` instead.

v0.4 does not open until step 9 is complete: with few users, every manual list is worked before the
switch, so no erasure or restriction is pending while v0.4 serves.

## 2. Per-user decision

Read from v0.5's `privacy_compliance` before anything is written. If it cannot be read, the run
stops (fail closed).

```mermaid
flowchart TD
    U([v0.5 user]) --> M{Maps to a<br/>v0.4 id?}
    M -- no --> S1[Skip: data and account stay on v0.5]
    M -- yes --> E{Erased on v0.5?}
    E -- yes --> S2[Data and account not carried<br/>v0.4 account disabled + logged out<br/>list: re-run erasure on v0.4]
    E -- no --> W{Erasure deferred /<br/>pending confirmation?}
    W -- yes --> D1[Carry data<br/>disable + log out on v0.4<br/>list: submit erasure on v0.4 later]
    W -- no --> R{Restricted, Art. 18?}
    R -- yes --> D2[Data not carried unless --allow-restricted<br/>disable + log out on v0.4<br/>list: re-enable when lifted]
    R -- no --> C{Consent withdrawn,<br/>deletion unfinished?}
    C -- yes --> P[Carry everything except that store<br/>list: delete that store on v0.4]
    C -- no --> N[Carry data and account]
    P --> H
    N --> H{Legal hold / Art. 21 objection /<br/>CCPA request?}
    H -- yes --> L[List only: stop that processing on v0.4]
    H -- no --> OK([Normal])
    L --> OK
```

| v0.5 state | Data to v0.4 | v0.4 account | Manual action |
|---|---|---|---|
| Normal | carried | carried | — |
| Erased | not carried | not carried; an existing one **disabled + logged out** | re-run erasure on v0.4 (pre-cutover data), then delete the account |
| Erasure deferred / pending confirmation | carried | **disabled + logged out** | submit the erasure on v0.4 once it proceeds |
| Restricted (Art. 18) | not carried (unless `--allow-restricted`) | **disabled + logged out** | re-enable when the restriction is lifted |
| Consent withdrawn, deletion unfinished | carried except that store | carried | delete that store's data on v0.4 |
| Legal hold / objection / CCPA | carried | carried | stop the related processing on v0.4 |
| No v0.4 id in the mapping | not carried | not carried | — |

Then every v0.4 account is checked against the v0.5 export: one v0.5 no longer has (deleted there,
however — v0.5 records no account deletion) is kept but **disabled + logged out** too
(`absent_on_v05`); one the mapping file left out on purpose is disabled the same way but listed as
`not_migrated: <note>`, since v0.5 never had it. Service accounts are never disabled, and a re-run never re-enables one. All of
them are on `accounts-disabled` with the reason (`rules.disable_reason`).

Disabling stops sign-in and refresh. It does not stop an access token already issued (v0.4's
lifespan is 14 days and its gateway checks signatures only): on a v0.4 that served users before
cutover, the signing key is rotated and v0.4's Module 13 restarted before it opens.

## 3. Per-record rule

Applied by every store leg, for users the per-user decision carries.

```mermaid
flowchart TD
    R([Record]) --> A{On v0.5?}
    A -- yes --> B{On v0.4?}
    B -- no --> W1[Write to v0.4]
    B -- yes --> C{Same content?}
    C -- yes --> K1[Leave as is]
    C -- no --> W2[Overwrite with v0.5's<br/>MemVID: old file set aside, not deleted]
    A -- no --> D{v0.5 recorded<br/>a deletion?}
    D -- yes --> L1[Keep on v0.4<br/>list it as deleted on v0.5]
    D -- no --> K2[Keep on v0.4<br/>known limitation]
```

| Case | Action |
|---|---|
| On both, same content | leave as is |
| On both, different | overwrite with v0.5's (v0.4 was read-only while v0.5 was live) |
| Only on v0.5 | write to v0.4 |
| Only on v0.4, v0.5 recorded its deletion | keep; list it for the operator |
| Only on v0.4, no record | keep (known limitation, §6) |

The tool never deletes v0.4 data on its own.

## 4. What v0.5 records

| Kind | What can be determined | Source on v0.5 |
|---|---|---|
| GDPR state | erased / deferred / pending, withdrawals with per-store progress, active restriction, active hold, objection, CCPA request | `privacy_compliance`: `gdpr_erasure_jobs`, `gdpr_restriction_log`, `gdpr_legal_holds`, `gdpr_objection_log`, `ccpa_request_log` |
| Recorded deletion | asset destroyed | `asset_management.audit_log`, `Destroy` with `success` |
| Recorded deletion | whole personal database deleted | `personal_db.personal_db_audit`, `action='delete'` |
| State on the record | person deleted (soft), source expired, moderator removed / flagged, asset archived | `Identity.identity_status`, `SourceExpiry`, `review_status`, `commit_history.status` |
| **Not recorded** | memory session / all memory / long-term deleted; one asset version's index deleted; single records or graph edges changed; account deleted outside erasure | none (Module 26 writes no audit; the realm has user and admin events off) |

## 5. Store legs

| Leg | What it does | v0.5-only content |
|---|---|---|
| 24 ArcadeDB | per user: provision the database through v0.4's Module 25 if missing, reverse records and edges, dates back to v0.4's format | v0.5-only types and properties, derived facts, soft-deleted persons, expired sources, moderator-removed content: not carried |
| 03 PostgreSQL | per table: owner mapped back, forward rewrites undone, UPSERT | v0.5-only tables and columns, destroyed / expired asset rows: not carried |
| 06 Keycloak | import the v0.5 export under the v0.4 id; same id → overwrite | roles / groups v0.4 lacks dropped; same username or email under another id → conflict, not imported |
| 04 lakeFS | no v0.4 repository → restore and settle branches; existing → graft v0.5's new commits | erased / restricted / unmapped users' branches removed |
| 26 MemVID | copy files and the session index | — |

Each leg re-reads v0.4 after writing and compares with its plan. Exit code 0 only when every
configured leg passed with no failure or conflict: that is the go / no-go. A leg with nothing to
roll back is skipped, not passed; a run where every selected leg had nothing exits 0 and says so.
Identity photos move from the head of main and of the user's branch only. A user with a face
withdrawal, finished or not, keeps none: v0.5's withdrawal deletes only the ArcadeDB face layer,
its photo files stay in lakeFS. A person v0.5 deleted (soft) keeps its photo files there too; they
go back without a seed `Face`, so v0.4's matcher never uses them (§6).

## 6. Known limitations

- A fresh v0.4 lakeFS repository is restored from v0.5's ref dump, so it holds every v0.5 commit,
  those of erased, restricted and unmapped users included: their branches are deleted, but a commit
  id still lists their file names and paths (never the bytes -- only reversed users' files are
  copied). v0.5 keeps the same commit records after an erasure, lakeFS history being immutable.

- Seed photo files of a person deleted on v0.5 are copied to v0.4's lakeFS: v0.5 keeps them on a
  (soft) delete, and the 04 leg does not read ArcadeDB to tell them apart. Without its seed
  `Face` nothing on v0.4 uses them.

- What a user deleted on v0.5 without v0.5 recording it comes back on v0.4: memory sessions,
  single records, graph edges, accounts deleted outside erasure.
- v0.4 is assumed read-only from cutover to rollback (cutover stops its writes: gateway
  read-only, or v0.4 stopped). A change made on v0.4 in that window anyway is overwritten by v0.5's.
- v0.4 has no table for restrictions, holds, objections or CCPA requests: the lists are the only
  thing enforcing them until the operator acts.

## 7. Failure handling

```mermaid
flowchart LR
    F([A leg fails]) --> G[Other legs still run<br/>report names the failure]
    G --> H{Fix and re-run?}
    H -- yes --> R[Undo v0.4<br/>wipe + redeploy, or restore the cold copy]
    R --> I[Dry run, then real run again]
    H -- no --> J([Abandon: undo v0.4,<br/>v0.4 stays closed, unfreeze v0.5])
```

A re-run without the undo is also safe (matching records are skipped, nothing duplicated), but
the undo gives a clean start. Nothing the rollback does touches v0.5.

## Design decisions

- v0.4 is read-only while v0.5 is live: only one version takes writes at a time.
- The rollback can be undone (step 5): a fresh v0.4 is wiped and redeployed; an existing one gets
  a cold copy first, v0.4 having no backup tool.
- Every manual list is worked before v0.4 opens (step 9), recorded deletions included: the tool
  still never deletes on its own, a person applies each line.
- Restricted users' accounts are disabled by the tool; the privacy owner reviews each one in
  step 9 and keeps it disabled or re-enables it within Art. 18.
- MCP agents sign in as their Keycloak client, not as their owner: the client of every disabled
  account is disabled too (owner read from v0.4 Module 27's Redis; a fresh v0.4 has none).
