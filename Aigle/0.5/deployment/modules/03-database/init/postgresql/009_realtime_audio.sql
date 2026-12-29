-- RA-9 / RTA-X7 (VIE01-302 / VIE01-327): Module 34 session recordings.
--
-- Applied on a fresh volume and again on every deploy (postgres-migrate); keep every statement re-runnable.
-- Module 34 also creates the database and the table itself on first use.

-- 34-realtime-audio
SELECT 'CREATE DATABASE realtime_audio' WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'realtime_audio')\gexec

\connect realtime_audio

CREATE TABLE IF NOT EXISTS rt_audio_recordings (
    id          UUID PRIMARY KEY,
    user_id     VARCHAR(255) NOT NULL,
    session_id  VARCHAR(64)  NOT NULL UNIQUE,
    fid         VARCHAR(255) NOT NULL,            -- SeaweedFS file id of the WAV
    duration_s  INTEGER      NOT NULL,
    size_bytes  BIGINT       NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ  NOT NULL,            -- created_at + RT_RECORDING_RETENTION_DAYS (90)
    erased_at   TIMESTAMPTZ                       -- GDPR erasure, consent withdrawal or retention
);
CREATE INDEX IF NOT EXISTS idx_rt_audio_recordings_user_id ON rt_audio_recordings (user_id);
CREATE INDEX IF NOT EXISTS idx_rt_audio_recordings_expires_at ON rt_audio_recordings (expires_at) WHERE erased_at IS NULL;
