-- PRIV-X5: Erasure completion evidence (Module 33)
--
-- gdpr_erasure_jobs.evidence is set once, when an erasure job completes:
-- lakefs_gc_run_id, mlflow_artifacts_deleted, backup_expiry_date and
-- unresolvable_items (each with its reason). NULL for every other job type
-- and for erasures that have not completed.
--
-- Module 33 also runs this statement at start-up, so an existing deployment
-- needs no manual step. To apply it by hand anyway:
-- `psql -h $POSTGRES_HOST -U $POSTGRES_USER -d privacy_compliance -f 013_gdpr_erasure_evidence.sql`

\connect privacy_compliance

ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS evidence JSONB;
