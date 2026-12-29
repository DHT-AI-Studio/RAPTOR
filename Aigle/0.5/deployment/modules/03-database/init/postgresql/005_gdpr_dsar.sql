-- GD-4 / VIE01-249: Data Subject Access Request (Module 33)
--
-- Reuses gdpr_erasure_jobs (type = 'dsar') for the async path only -- an
-- account with more than GD_DSAR_ASYNC_THRESHOLD indexed items, or one
-- whose synchronous assembly overruns its budget. `result` holds the
-- finished DSAR report; NULL for erasure/export jobs, and cleared again
-- past GD_DSAR_RESULT_TTL_HOURS (reusing GD-2's expires_at column).
--
-- Applied on a fresh volume and again on every deploy (postgres-migrate); keep every statement re-runnable.

\connect privacy_compliance

ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS result JSONB;
