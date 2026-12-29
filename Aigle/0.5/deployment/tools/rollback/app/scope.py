"""The v0.4 / v0.5 boundary: what a rollback ORPHANS versus what it REVERSES into v0.4.

v0.5-only (orphan) is the additive schema -- v0.5 created these and v0.4 never had them, so a
rollback has no v0.4 target for their rows. They are left in v0.5 (orphaned, never deleted from
the live store, and the backup is never touched). Grounded on the init SQL: 001_init.sql is the
v0.4 base, 002–012 are the v0.5 GDPR/CCPA/realtime additions -- and on the
reversibility matrix for the ArcadeDB document types.

Everything else existed in v0.4 and is reverse-converted into it.
"""
from __future__ import annotations

# Module 25's type names in the per-user user_<sub> ArcadeDB databases, as in data-migration's personal_db.KEYS.
# v0.5-only document types (matrix P12/P21): no v0.4 target -> orphan.
ARCADEDB_V05_ONLY = frozenset({
    "TemporalJob", "TemporalJobSegment", "TemporalReasoning", "TemporalCandidate", "SourceExpiry",
})
# Existed in v0.4 -> reverse into v0.4.
ARCADEDB_V04 = frozenset({
    "Source", "Chunk", "Entity", "TemporalFact", "FaceTrace", "Face", "FaceGroup", "Identity",
    "IdentityHistory",
})

# PostgreSQL as (database, table) pairs -- the reverse tool and the orphan counter both key off
# these, so the boundary lives here and not in two hardcoded lists.
# v0.5-only (002_gdpr/006-013 GDPR + CCPA, 009 realtime audio, CM-5 moderation): no v0.4 target
# -> orphan. (moderation_flags is Module 23's only new table -- v0.5-era, per the matrix;
# gdpr_authorized_agent_requests is 012's, recorded as orphaned in the matrix §5.)
PG_V05_ONLY = frozenset({
    ("privacy_compliance", "gdpr_consent_history"),
    ("privacy_compliance", "gdpr_access_log"), ("privacy_compliance", "gdpr_restriction_log"),
    ("privacy_compliance", "gdpr_objection_log"), ("privacy_compliance", "gdpr_legal_holds"),
    ("privacy_compliance", "ccpa_request_log"), ("guardrails", "moderation_flags"),
    ("realtime_audio", "rt_audio_recordings"),
    ("privacy_compliance", "gdpr_authorized_agent_requests"),
})
# Existed in v0.4 (001_init.sql, 002_gdpr.sql, or Module 04's asset_management) -> reverse into v0.4.
# gdpr_erasure_jobs is 002_gdpr.sql's, and 002's base shape is identical in v0.4 and v0.5 -- v0.5
# only ADDs columns (003/005 are v0.4; 012/013 are the v0.5-only ones the write skips), so it has
# a v0.4 target and reverses rather than orphans. (gdpr_access_log stays orphaned on purpose: v0.4
# only ever held GD-3's empty placeholder -- a different, incompatible shape that was never written
# to -- so there is no like-for-like v0.4 row to reverse into; the forward tool reads the same
# placeholder as no_data and stops if it ever holds rows.)
PG_V04 = frozenset({
    ("personal_db", "personal_db_audit"), ("personal_db", "personal_index_events"),
    ("asset_management", "commit_history"), ("asset_management", "audit_log"),
    ("benchmark", "benchmark_schemas"), ("benchmark", "benchmark_runs"),
    ("privacy_compliance", "gdpr_erasure_jobs"),
})
