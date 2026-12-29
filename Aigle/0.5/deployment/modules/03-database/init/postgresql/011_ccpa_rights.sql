-- PRIV-X6: CCPA correction, sensitive-data limit and opt-out of sale (Module 33)
--
-- 002_gdpr.sql defines this table for fresh volumes; this file applies the
-- same, idempotent DDL to an existing deployment.
-- Applied on a fresh volume and again on every deploy (postgres-migrate); keep every statement re-runnable.
-- Module 33 also runs this DDL at start-up (app/services/ccpa_state.py).

\connect privacy_compliance

-- One row per CCPA request (correction, limit_sensitive, opt_out_of_sale),
-- with its 45-day response deadline (CCPA § 1798.130(a)(2)). detail holds
-- only non-sensitive keys (e.g. the corrected field's name, never its value).
-- Kept as a legal record, like gdpr_restriction_log.
CREATE TABLE IF NOT EXISTS ccpa_request_log (
    id              BIGSERIAL PRIMARY KEY,
    user_id         VARCHAR(255) NOT NULL,
    request_type    VARCHAR(32)  NOT NULL,
    status          VARCHAR(16)  NOT NULL DEFAULT 'pending',
    requested_at    TIMESTAMPTZ  NOT NULL DEFAULT now(),
    response_due_at TIMESTAMPTZ  NOT NULL DEFAULT now() + INTERVAL '45 days',
    completed_at    TIMESTAMPTZ,
    detail          JSONB        NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_ccpa_request_log_user
    ON ccpa_request_log (user_id, requested_at DESC);
