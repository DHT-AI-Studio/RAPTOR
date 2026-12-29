-- GD-1 / VIE01-246: Cross-Store Right-to-Erasure Orchestrator (Module 33)
--
-- Applied on a fresh volume and again on every deploy (postgres-migrate); keep every statement re-runnable.

-- 33-privacy-compliance-service
SELECT 'CREATE DATABASE privacy_compliance' WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'privacy_compliance')\gexec

\connect privacy_compliance

CREATE TABLE IF NOT EXISTS gdpr_erasure_jobs (
    job_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id        VARCHAR(255) NOT NULL,
    requested_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),
    requested_by   VARCHAR(255) NOT NULL,
    status         VARCHAR(50)  NOT NULL DEFAULT 'pending',
    store_statuses JSONB        NOT NULL DEFAULT '{}',
    completed_at   TIMESTAMPTZ,
    notes          TEXT
);

CREATE INDEX IF NOT EXISTS idx_gdpr_erasure_jobs_user_id      ON gdpr_erasure_jobs (user_id);
CREATE INDEX IF NOT EXISTS idx_gdpr_erasure_jobs_status       ON gdpr_erasure_jobs (status);
CREATE INDEX IF NOT EXISTS idx_gdpr_erasure_jobs_requested_at ON gdpr_erasure_jobs (requested_at DESC);

-- GD-5 / VIE01-250: consent history. Append-only legal record of every
-- consent change (GDPR Art. 7(1): the controller must be able to demonstrate
-- consent) -- kept 7 years per GD-3's seeded gdpr_consent_history policy
-- (auto_delete=false). 006_gdpr_consent.sql repeats the same DDL.
CREATE TABLE IF NOT EXISTS gdpr_consent_history (
    id             BIGSERIAL PRIMARY KEY,
    user_id        VARCHAR(255) NOT NULL,
    purpose        VARCHAR(64)  NOT NULL,
    action         VARCHAR(16)  NOT NULL CHECK (action IN ('grant', 'withdraw')),
    timestamp      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    -- SHA-256 of the request's X-Forwarded-For -- never the raw IP.
    ip_hash        CHAR(64),
    policy_version VARCHAR(32),
    -- user | registration_default | first_read_default
    source         VARCHAR(32)  NOT NULL DEFAULT 'user'
);
CREATE INDEX IF NOT EXISTS idx_gdpr_consent_history_user_purpose
    ON gdpr_consent_history (user_id, purpose, timestamp DESC);

-- Immutable: rows can only ever be appended.
CREATE OR REPLACE FUNCTION gdpr_consent_history_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'gdpr_consent_history is append-only (% not allowed)', TG_OP;
END;
$$ LANGUAGE plpgsql;
CREATE OR REPLACE TRIGGER trg_gdpr_consent_history_no_update_delete
    BEFORE UPDATE OR DELETE ON gdpr_consent_history
    FOR EACH ROW EXECUTE FUNCTION gdpr_consent_history_append_only();
CREATE OR REPLACE TRIGGER trg_gdpr_consent_history_no_truncate
    BEFORE TRUNCATE ON gdpr_consent_history
    FOR EACH STATEMENT EXECUTE FUNCTION gdpr_consent_history_append_only();

-- GD-7 / VIE01-252: data access audit log (GDPR Art. 30). One row per
-- request to a personal-data route (Module 13's audit middleware), written
-- by Module 33. Retention: GD-3's gdpr_access_log policy (365 days,
-- auto_delete) keyed on `timestamp`. Replaces GD-3's placeholder table of
-- the same name (004_gdpr_retention.sql); existing deployments get this
-- shape from 007_gdpr_access_log.sql.
CREATE TABLE IF NOT EXISTS gdpr_access_log (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         VARCHAR(255),                -- whose data (NULL: no single subject, e.g. an admin listing)
    accessor_id     VARCHAR(255) NOT NULL,       -- JWT sub of the requester
    endpoint        VARCHAR(512) NOT NULL,
    method          VARCHAR(16)  NOT NULL,
    data_categories VARCHAR(64)[] NOT NULL DEFAULT '{}',
    purpose         VARCHAR(64),
    timestamp       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    ip_hash         VARCHAR(64)                  -- SHA-256 of X-Forwarded-For, never the raw IP
);
CREATE INDEX IF NOT EXISTS idx_gdpr_access_log_timestamp      ON gdpr_access_log (timestamp);
CREATE INDEX IF NOT EXISTS idx_gdpr_access_log_user_timestamp ON gdpr_access_log (user_id, timestamp DESC);

-- PRIV-X3 / VIE01-357: restriction of processing (GDPR Art. 18) -- the
-- ticket's (id, user_id, restricted_at, lifted_at, reason). One row per
-- restriction; lifted_at stays NULL while it is in force, and the partial
-- unique index allows at most one such open row per user. Kept as a legal
-- record, like gdpr_consent_history.
CREATE TABLE IF NOT EXISTS gdpr_restriction_log (
    id            BIGSERIAL PRIMARY KEY,
    user_id       VARCHAR(255) NOT NULL,
    restricted_at TIMESTAMPTZ  NOT NULL DEFAULT now(),
    lifted_at     TIMESTAMPTZ,
    reason        TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_gdpr_restriction_log_open
    ON gdpr_restriction_log (user_id) WHERE lifted_at IS NULL;

-- PRIV-X3 / VIE01-357: objection to processing (GDPR Art. 21). One row per
-- objection.
CREATE TABLE IF NOT EXISTS gdpr_objection_log (
    id                 BIGSERIAL PRIMARY KEY,
    user_id            VARCHAR(255) NOT NULL,
    processing_purpose VARCHAR(64)  NOT NULL,
    objected_at        TIMESTAMPTZ  NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_gdpr_objection_log_user
    ON gdpr_objection_log (user_id, objected_at DESC);

-- PRIV-X4 / VIE01-358: legal holds (GDPR Art. 17(3)) -- the ticket's (id,
-- user_id, reason, authority, placed_at, hold_until, released_at). While a
-- hold is open (released_at NULL, hold_until not reached) an erasure request
-- is deferred; the daily expiry job sets released_at and runs it. At most one
-- open hold per user. Kept as a legal record, like gdpr_restriction_log.
CREATE TABLE IF NOT EXISTS gdpr_legal_holds (
    id          BIGSERIAL PRIMARY KEY,
    user_id     VARCHAR(255) NOT NULL,
    reason      VARCHAR(255) NOT NULL,
    authority   VARCHAR(255) NOT NULL,
    placed_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),
    hold_until  DATE         NOT NULL,
    released_at TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_gdpr_legal_holds_open
    ON gdpr_legal_holds (user_id) WHERE released_at IS NULL;

-- PRIV-X6: one row per CCPA request (correction, limit_sensitive,
-- opt_out_of_sale) with its 45-day response deadline (CCPA § 1798.130(a)(2)).
-- detail holds only non-sensitive keys (the corrected field's name, never its
-- value). Kept as a legal record. Existing deployments: 011_ccpa_rights.sql.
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
