-- PRIV-X2: email confirmation of erasure and export requests, and CCPA
-- authorized-agent requests (Module 33)
--
-- Applied on a fresh volume and again on every deploy (postgres-migrate); keep every statement re-runnable.
-- Module 33 also runs this DDL at start-up (app/services/request_confirmation.py).

\connect privacy_compliance

-- confirmation_token: SHA-256 of the emailed link's token, never the token
-- itself; cleared once used or expired, so each link works once.
-- A job waits in status 'pending_confirmation' until confirmed_at is set, or
-- becomes 'expired' once confirmation_expires_at (24h) passes.
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS confirmation_token      TEXT;
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS confirmation_expires_at TIMESTAMPTZ;
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS confirmed_at            TIMESTAMPTZ;
-- agent_id: the CCPA authorized agent (Keycloak user id) the request came
-- through, once a gdpr-admin approved it; NULL for every other request.
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS agent_id                VARCHAR(255);

-- CCPA authorized agents (Cal. Code Regs. tit. 11 § 7063): an agent's request
-- for a data subject's erasure or export, with the authorization the subject
-- signed (a PDF in SeaweedFS bucket raptor-gdpr-agent-authorizations; only
-- its key, SHA-256 and size here). A gdpr-admin approves or rejects it by
-- review_due_at (10 business days). Legal record: kept, with its PDF, for
-- GD_AGENT_RECORD_RETENTION_DAYS (3 years) after submitted_at, then deleted
-- by Module 33's daily run. subject_user_id is NULL when no account has
-- subject_email (the request can then only be rejected).
CREATE TABLE IF NOT EXISTS gdpr_authorized_agent_requests (
    id                UUID         PRIMARY KEY,
    agent_id          VARCHAR(255) NOT NULL,
    subject_email     VARCHAR(320) NOT NULL,
    subject_user_id   VARCHAR(255),
    request_type      VARCHAR(16)  NOT NULL CHECK (request_type IN ('erasure', 'export')),
    status            VARCHAR(16)  NOT NULL DEFAULT 'pending_review'
                      CHECK (status IN ('pending_review', 'approved', 'rejected')),
    document_key      TEXT         NOT NULL,
    document_sha256   CHAR(64)     NOT NULL,
    document_bytes    INTEGER      NOT NULL,
    submitted_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    review_due_at     TIMESTAMPTZ  NOT NULL,
    reviewed_at       TIMESTAMPTZ,
    reviewed_by       VARCHAR(255),
    review_note       TEXT,
    power_of_attorney BOOLEAN      NOT NULL DEFAULT false,
    job_id            UUID
);
CREATE INDEX IF NOT EXISTS idx_gdpr_agent_requests_review
    ON gdpr_authorized_agent_requests (status, review_due_at);
CREATE INDEX IF NOT EXISTS idx_gdpr_agent_requests_agent
    ON gdpr_authorized_agent_requests (agent_id, submitted_at DESC);
CREATE INDEX IF NOT EXISTS idx_gdpr_agent_requests_subject
    ON gdpr_authorized_agent_requests (subject_user_id);
