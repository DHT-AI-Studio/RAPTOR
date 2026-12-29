# Reversibility matrix — v0.4 → v0.5

Documents which schema/data changes between v0.4 and v0.5 are reversible, and the
forward-recovery procedure for the ones that are not. Companion to
[restore-verify](../../restore-verify/README.md) (the backup side) and the
[data-migration tool](../../data-migration/README.md) (the forward move);
this is the [rollback runbook](RUNBOOK.md)'s input — it answers "if v0.5 fails, what can actually
be undone, and what can only be recovered forward."

**Baseline.** Diffed the v0.4 code line against v0.5. v0.4 branched from a v0.5 pre-release,
so this is a sibling-branch diff, not a linear upgrade. §5 lists what v0.5 added after the first
diff.

**Method.** Every row below was read off the actual code of the two versions
(`schema_init.py`, `source_expiry.py`, the PostgreSQL init SQL `001`–`011`, module 23's
`db/schema.py`, and the API routers), not written speculatively ahead of the code. "Reversible" is assessed at the **schema/structure**
layer; the **data** layer (what a live host actually holds) is not pinned by any tag and is
handled separately in §5.

---

## 1. The schema layer is additive

Every structural change v0.4 → v0.5 is `CREATE … IF NOT EXISTS` — new tables, new columns,
new properties, new document types, new indexes. There is no `DROP`/`ALTER … TYPE`/column
removal anywhere in the migrated stores. Consequence: **v0.4 reads its own properties fine
after a rollback**; the v0.5-era additions are simply unknown to v0.4 (orphaned, not
destroyed).

### ArcadeDB (module 25, per-user `user_<sub>`) — `schema_init.py`, `source_expiry.py`

- **Chunk**: `+capture_time`, `+capture_time_source`, `+pii_flag`,
  `+moderation_flags`, `+review_status`.
- **Source**: `+generation`, `+capture_time`, `+capture_time_source`,
  `+moderation_flags`, `+review_status`.
- **TemporalFact**: temporal v2 — original dates (`time_start_raw`, `time_end_raw`), canonical
  dates (`timeline_id`, `s_state`, `e_state`, `s_lo/s_hi/e_lo/e_hi`, `precision`, `timezone`,
  `normalizer_version`, `migration_version`, `quarantine_reason`, `requires_reextraction`,
  `reextraction_reason`), the v2 contract (`axis`, `time_unit`, `extent`, `anchor`, `date_text`,
  `source_sentence`, `evidence_offsets`, `confirmed_active_at`, `confirmed_active_hi`, `derived`, `support_ids`,
  `network_version`, `media_start_ms`, `media_end_ms`, `extractor_version`, `links`), reference
  terms (`ref_terms`, added after the baseline, see §5).
- **New document types**: `TemporalJob`, `TemporalJobSegment`, `TemporalReasoning`,
  `TemporalCandidate`; plus `SourceExpiry` (`source_expiry.py`).
- **New indexes**: `Chunk(review_status)`, `Source(review_status)`,
  `TemporalFact(timeline_id,s_lo)`, `(timeline_id,e_hi)`, `(entity_id,s_lo)`, `(s_state)`,
  `(migration_version)`.
- **Face layer**: `Identity.identity_status` value domain widened `pending|active|merged`
  → `…|deleted` (a comment/domain change, not structural).

### PostgreSQL (modules 33 / 25 / 22 / 23 / 34)

- **`001_init.sql`**: `benchmark_schemas` `+owner_id` `+idx_bs_owner`.
  The `tkg` database and its `temporal_facts` table are **commented out** — module 19 is
  deprecated (replaced by module 25's ArcadeDB), confirmed empty on a live deployment.
- **`002_gdpr.sql`** (fresh volume) / **`006`–`011`** (existing deployments): new tables
  `gdpr_consent_history` (append-only trigger), `gdpr_access_log`,
  `gdpr_restriction_log` + `gdpr_objection_log`,
  `gdpr_legal_holds`, `ccpa_request_log`, and a new
  `realtime_audio` database with `rt_audio_recordings` (module 34, `009`).
- **`004_gdpr_retention.sql`**: the `gdpr_access_log` **placeholder** is removed (its real
  shape moved to `002`/`007`); new retention-policy rows `moderation_flags` (90d),
  `moderation_flags_actionable` (1095d), `voice_recordings` (90d), `loki_logs` (30d).
- **module 23 `db/schema.py`**: `moderation_flags` is the **only** new table —
  `guardrail_policies` and `guardrail_violations` already existed on v0.4.

### The three non-additive exceptions (none loses data)

1. **`tkg` DB removed** — deprecated module 19, confirmed empty live. Nothing to lose.
2. **`gdpr_access_log` placeholder → real shape** — v0.4's placeholder held 0 rows
   (`007` refuses to drop it if non-empty, so a populated placeholder would stop the run
   rather than lose data).
3. **`SSO.py` → `sso.py`** — a filename case-rename, not a deletion; the router still exists.

---

## 2. Reversibility matrix (per store, by inventory decision)

`decision` is from [`inventory.yaml`](../../data-migration/inventory.yaml).
"Orphaned" = v0.5-era data written into a new property/table that v0.4 does not read or
write — left in place, **not destroyed**.

### migrate (data moves v0.4 → v0.5; rollback returns to the intact v0.4 copy)

| Store | Module | New in v0.5 (grounded) | Reversible? | Forward recovery if not |
|---|---|---|---|---|
| `arcadedb_personal` | 25 (owned by; the rollback tool selects it with `-m 24` -- 24 is the operational module, arcadedb-server, the data host build.py backs up and freezes) | temporal v2 props, `moderation_flags`/`review_status`/`capture_time`, `TemporalJob`/`Segment`/`Reasoning`/`Candidate` + `SourceExpiry` types | ✅ structural (additive) | the [rollback tool](../README.md) reverses **TemporalFact** (drops the v0.5-era props, restores the original dates); the other v0.5-era props and the v0.5-only types stay **orphaned** (v0.4 ignores them) |
| `pg_gdpr_records` | 33 | `gdpr_consent_history` (append-only), `access_log`, `restriction_log`, `objection_log`, `legal_holds`, `ccpa_request_log` | ✅ additive | v0.5-era legal records orphaned; append-only tables can't be edited — accept the loss |
| `pg_personal_db_events` | 25 | deletion audit + dedup (owner mapped, `event_id` recomputed) | ✅ additive + forward transform | — |
| `keycloak_users` | 06 | accounts moved keeping their id; realm config is `rebuild` | ✅ (id kept) | realm config regenerated from the repo |
| `object_storage_assets` | 04 | lakeFS history restored with the **same commit ids** | ✅ | — |
| `memvid` + `redis_memory_index` | 26 | files copied byte-for-byte + session index | ✅ | — |
| `pg_benchmark_owned` | 22 | `benchmark_schemas.owner_id` column | ✅ additive column | — |
| `pg_moderation_flags` | 23 | `moderation_flags` table (only new table in mod 23) | ✅ additive | — |
| `pg_guardrail_policies` | 23 | (table existed on v0.4; migrate is a reviewed follow-up) | ✅ | — |

### rebuild (v0.5 regenerates from migrated data or the repo — nothing copied)

`configuration_env`, `keycloak_realm_config`, `kafka_topics`, `monitoring` — rollback does
not need them from v0.4; they are regenerated. Reversible by construction.

### retain_read_only (stays on the v0.4 host, read-only, until its own retention ends)

`pg_guardrail_violations`, `logs`, `nfs_aiml_and_training`, `pg_raptor_legacy_asset_tables`
— never moved, so never at risk; rollback finds them untouched on v0.4.

### exclude (not copied, not kept beyond v0.4 decommission)

`redis_gdpr_flags`, `seaweedfs_gdpr_exports`, `seaweedfs_backup_volume`,
`pg_benchmark_experiments`, `mlflow`, `pg_structural_only`, `redis_transient`,
`redis_mcp_records`, `voice_biometrics`, `nfs_media_tmp`, `retired_global_indexes`,
`migration_bookkeeping` — out of the migration entirely.

---

## 3. The two genuinely irreversible points

Everything in §1–2 is reversible at the structural layer. Only two things are not:

1. **Migration bookkeeping DROP.** `MigrationLedger` / `MigrationEdge` (ArcadeDB) and
   `raptor_migration.ledger` (PostgreSQL) are the migration's provenance. The
   [DETAILS "Bookkeeping"](../../data-migration/docs/DETAILS.md) procedure drops
   them once the migration is **accepted**
   (`DROP TYPE MigrationEdge IF EXISTS UNSAFE`, `DROP SCHEMA raptor_migration CASCADE`).
   After that drop, a re-run no longer recognises the migrated data and stops at "already
   holds data this migration did not write" — i.e. **once accepted-and-cleaned, you can no
   longer tell migrated rows from v0.5-native ones.** Forward recovery: none; this is a
   one-way door. Do it only after acceptance is final.
2. **`--resync` is not a rollback tool.** It puts back *source values* for records a user
   has since changed, but it **does not re-create edges deleted after migration** (their
   `MigrationEdge` row remains, so a merge that moved a group stays moved). Anyone treating
   `--resync` as "undo the migration" will silently keep v0.5's deletions.

---

## 4. The API/feature layer — lost on rollback, separate from schema

The schema above is additive, but v0.5 also adds **whole feature areas** that v0.4 does not
have. A rollback to v0.4 runs v0.4's own older API, so these disappear — this is *feature
regression*, not data loss, and the runbook states it separately ([RUNBOOK §6](RUNBOOK.md)):

- **temporal** (module 25 `temporal.py`) — depends on the temporal v2 props + `SourceExpiry`.
- **privacy / CCPA** (module 33 `records` / `rights` / `ccpa` / `consent` / `reports`) —
  depends on SQL `006`–`011`.
- **guardrail expansion** (module 23 `coverage` / `moderation_flags` / `check_v0_2`).
- **inference** (module 35 `text` / `voice`) — depends on `009_realtime_audio`.
- **MCP `docagent`** (module 27).

Existing routers were *modified* (module 13 `search.py` +133/−63, module 25
`search.py`/`index.py`) but **no router was deleted**, so v0.4's equivalents still serve —
v0.4 just lacks v0.5's improved behaviour. The new API areas and the new schema are coupled
(temporal.py ↔ temporal v2; privacy APIs ↔ SQL 006–011), so the two layers roll back
together — you cannot revert one without the other.

---

## 5. Caveats

- **The running host's schema can diverge from the code.** An init SQL file may never have
  run on a given host, and the migration tool reads the actual store, not the git tree. The code schema above is the **designed** baseline; what a live
  host holds is whatever was actually applied. Ground any real rollback decision on the live
  store, not on this matrix alone.
- **The data layer is not pinned by a tag.** The v0.4 tag identifies its *code*; the
  data a rollback restores is the store's state at rollback time. Both layers must be
  recorded together when a rollback is rehearsed.
- **TKG contract v2.** It wired the existing temporal contract end to end, it added no new property. Two things did
  move: `012`/`013` added a v0.5-only GDPR table (`gdpr_authorized_agent_requests`) after this
  matrix was diffed (orphaned like the rest of §1's PostgreSQL set), and the rollback tool's
  TemporalFact strip list was extended to the full v0.5-era set this matrix already recorded.
- **`ref_terms`.** One more v0.5-era
  TemporalFact property — `ref_terms` (a LIST OF STRING of reference keys, runtime-written
  by the indexer) — plus two indexes (`ref_terms BY ITEM`, `source_version_id`). The rollback
  tool's strip list covers `ref_terms`; no other property, type, edge or PostgreSQL table moved.
- **`confirmed_active_hi`.** One more v0.5-era TemporalFact property,
  `confirmed_active_hi` (LONG, ms: the end of a confirmation's precision window, paired with
  `confirmed_active_at`); the rollback strip list and restore-verify's prop set cover it, and a
  unit test now diffs both lists against module 25's declared properties. Module 25 also stores
  a schema digest on each layer's anchor type (`raptorSchema`, a type CUSTOM attribute) so
  startup skips DDL already applied; it is type metadata, not record data, and v0.4 ignores it.
  No type, edge or PostgreSQL table moved.
