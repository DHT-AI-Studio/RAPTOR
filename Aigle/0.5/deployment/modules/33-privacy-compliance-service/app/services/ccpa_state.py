"""PRIV-X6: ccpa_request_log DDL, run by Module 33 at start-up (idempotent) so
a CCPA request never fails on a missing table. 03-database's 002_gdpr.sql
(fresh volumes) and 011_ccpa_rights.sql (existing ones) carry the same DDL."""

CCPA_REQUEST_LOG_DDL = """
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
"""
