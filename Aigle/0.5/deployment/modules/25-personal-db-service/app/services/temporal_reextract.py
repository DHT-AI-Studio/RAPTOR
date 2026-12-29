"""Re-extract one source's temporal facts from the Chunks already stored for it.

A source indexed before temporal jobs existed (the retired video path, say) has facts no job wrote, and a
source can need a newer extractor's pass. Its upload message is gone, but every Chunk it produced is
stored, so this rebuilds the job's segments from those rows the way the upload path builds them from the
message (kafka_consumer._temporal_segments): non-summary chunks, in chunk order, the evidence part of
their text only (temporal_jobs.evidence_text), with their page, heading, media times and the source's
capture time. Then it runs the ordinary temporal job, which replaces the source's facts with its own.

The job runs here, one segment's model call after another, so a re-extraction adds at most one call at a
time to the model's load. A source whose job at the current extractor version has already finished is left
alone unless --force, which drops that job (its segments, candidates and reasoning) and runs it again.

Run inside the Module 25 container:
    python -m app.services.temporal_reextract --branch <sub> --list                            # sources to re-extract
    python -m app.services.temporal_reextract --branch <sub> --version <version_id> --dry-run  # what would run
    python -m app.services.temporal_reextract --branch <sub> --version <version_id>            # run it
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from typing import Any

from app.core.config import settings
from app.services import temporal_jobs
from app.services.arcadedb_client import ArcadeDBClient, db_name_for
from app.services.indexer import version_exists
from app.temporal import anchor

logger = logging.getLogger("personal_db.temporal_reextract")

_CHUNKS = ("SELECT chunk_id, type, embedding_type, text, contextual_text, chunk_index, page_numbers, "
           "section_heading, start_sec, end_sec, capture_time, capture_time_source "
           "FROM Chunk WHERE version_id = :v")
_SOURCE_TIME = "SELECT capture_time, capture_time_source FROM Source WHERE version_id = :v"
_TEXT_CHUNKS = ("SELECT version_id, type, count(*) AS n FROM Chunk WHERE status = 'active' AND text IS NOT NULL "
                "AND (embedding_type IS NULL OR embedding_type <> 'summary') GROUP BY version_id, type")
_FILENAMES = "SELECT version_id, filename FROM Source WHERE status = 'active'"
_FACTS_BY_SOURCE = ("SELECT source_version_id AS v, count(*) AS n FROM TemporalFact "
                    "WHERE (derived IS NULL OR derived = false) AND (anchor IS NULL OR anchor <> 'capture') "
                    "GROUP BY source_version_id")
_OLD_FACTS_BY_SOURCE = ("SELECT source_version_id AS v, count(*) AS n FROM TemporalFact "
                        "WHERE (derived IS NULL OR derived = false) AND (anchor IS NULL OR anchor <> 'capture') "
                        "AND (extractor_version IS NULL OR extractor_version <> :ev) GROUP BY source_version_id")
_JOBS = "SELECT source_version_id, job_key, status FROM TemporalJob"
_FACTS = ("SELECT count(*) AS n FROM TemporalFact WHERE source_version_id = :v "
          "AND (derived IS NULL OR derived = false)")


def _ms(sec: Any) -> int | None:
    try:
        return round(float(sec) * 1000) if sec is not None else None
    except (TypeError, ValueError):
        return None


def segments_from_chunks(rows: list[dict[str, Any]], tz: str,
                         source_time: dict[str, Any] | None = None,
                         ) -> tuple[str | None, list[temporal_jobs.SourceSegment], temporal_jobs.Anchor]:
    """(media type, segments, anchor) for a source from its stored Chunk rows -- what the upload path would
    have given the job. The Chunk keeps a video moment's synthesized text and its contextual prefix, so the
    prefix is cut the same way. The anchor is the first chunk's capture time, else the Source's."""
    found: list[tuple[tuple, temporal_jobs.SourceSegment]] = []
    media: str | None = None
    raw: dict[str, Any] | None = None
    for n, row in enumerate(rows):
        text = row.get("text") or ""
        if row.get("embedding_type") == "summary" or not row.get("chunk_id") or not text.strip():
            continue
        evidence, offset = temporal_jobs.evidence_text(
            {"type": row.get("type"), "contextual_text": row.get("contextual_text")}, text)
        if not evidence.strip():
            continue
        pages = row.get("page_numbers") or []
        idx = row.get("chunk_index")
        found.append((
            (0, int(idx), n) if isinstance(idx, int) or (isinstance(idx, str) and idx.isdigit()) else (1, 0, n),
            temporal_jobs.SourceSegment(
                chunk_id=row["chunk_id"], text=evidence, text_offset=offset, seq=0,
                heading=row.get("section_heading") or "",
                page=",".join(str(p) for p in pages) if isinstance(pages, list) else str(pages),
                media_start_ms=_ms(row.get("start_sec")), media_end_ms=_ms(row.get("end_sec")))))
        media = media or row.get("type")
        if raw is None and row.get("capture_time"):
            raw = row
    raw = raw or (source_time if (source_time or {}).get("capture_time") else None)
    source_anchor = temporal_jobs.Anchor()
    if raw:
        when, why = anchor.validate(raw["capture_time"], raw.get("capture_time_source"), tz)
        source_anchor = temporal_jobs.Anchor(when, raw.get("capture_time_source"), why)
    segments = [seg for _, seg in sorted(found, key=lambda it: it[0])]
    for i, seg in enumerate(segments):
        seg.seq = i
    return media, segments, source_anchor


async def reextract(client: ArcadeDBClient, branch_id: str, version_id: str, *,
                    force: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """Re-extract one source version. Returns what happened: `status` is the job's final status, or why
    nothing ran (not_active, no_text, jobs_disabled, already_extracted, dry_run)."""
    db = db_name_for(branch_id)
    out: dict[str, Any] = {"branch_id": branch_id, "version_id": version_id}
    if not await version_exists(client, branch_id, version_id, status="active"):
        return {**out, "status": "not_active"}
    source = await client.query(db, _SOURCE_TIME, params={"v": version_id})
    media, segments, source_anchor = segments_from_chunks(
        await client.query(db, _CHUNKS, params={"v": version_id}),
        settings.temporal_default_timezone, source[0] if source else None)
    facts = await client.query(db, _FACTS, params={"v": version_id})
    out.update(media_type=media, segments=len(segments), facts_before=int(facts[0]["n"]) if facts else 0,
               anchor=source_anchor.time, anchor_reason=source_anchor.reason)
    if not segments:
        return {**out, "status": "no_text"}
    if not settings.temporal_jobs_enabled:
        return {**out, "status": "jobs_disabled"}
    if not dry_run:                  # a dry run changes nothing, schema included
        await temporal_jobs._ensure_job_schema(client, db)
    try:
        job = await temporal_jobs._job(client, db, temporal_jobs.job_key(branch_id, version_id))
    except Exception:  # noqa: BLE001 -- a database from before P12 has no TemporalJob type yet: no job
        job = None
    out["job_before"] = job.get("status") if job else None
    if job and job.get("status") in temporal_jobs.TERMINAL and not force:
        return {**out, "status": "already_extracted"}
    if dry_run:
        return {**out, "status": "dry_run"}
    if job and force:
        await temporal_jobs.delete_jobs(client, db, version_id)
    key = await temporal_jobs.enqueue(client, branch_id, version_id, media, segments, source_anchor)
    status = await temporal_jobs.run_job(client, branch_id, key)
    job = await temporal_jobs._job(client, db, key) or {}
    return {**out, "status": status, "reason": job.get("reason"), "facts": job.get("facts"),
            "unresolved": job.get("unresolved"), "segments_done": job.get("segments_done"),
            "segments_failed": job.get("segments_failed"),
            "segments_unsupported": job.get("segments_unsupported")}


async def list_sources(client: ArcadeDBClient, branch_id: str) -> list[dict[str, Any]]:
    """The user's active sources that have text but no finished job at the current extractor version, with
    why: `no_facts` (never extracted), `old_facts` (facts no job of this version wrote -- the retired video
    path's, or an older extractor's), `older_job` (only an older extractor version's job ran), `unfinished`
    (this version's job is queued or running). Reads only."""
    db = db_name_for(branch_id)
    chunks: dict[str, dict[str, Any]] = {}
    for r in await client.query(db, _TEXT_CHUNKS):
        row = chunks.setdefault(r["version_id"], {"version_id": r["version_id"], "type": r.get("type"), "chunks": 0})
        row["chunks"] += int(r["n"])
    names = {r["version_id"]: r.get("filename") for r in await client.query(db, _FILENAMES)}
    facts = {r["v"]: int(r["n"]) for r in await client.query(db, _FACTS_BY_SOURCE)}
    old = {r["v"]: int(r["n"]) for r in await client.query(db, _OLD_FACTS_BY_SOURCE,
                                                            params={"ev": temporal_jobs.EXTRACTOR_VERSION})}
    try:
        jobs = await client.query(db, _JOBS)
    except Exception:  # noqa: BLE001 -- a database from before P12 has no TemporalJob type yet: no jobs
        jobs = []
    current = {j["source_version_id"]: j.get("status") for j in jobs
               if j.get("job_key") == temporal_jobs.job_key(branch_id, j.get("source_version_id") or "")}
    older = {j["source_version_id"] for j in jobs}
    out = []
    for v, row in chunks.items():
        status = current.get(v)
        if status in temporal_jobs.TERMINAL:
            continue
        reason = ("unfinished" if status else "old_facts" if old.get(v) else
                  "older_job" if v in older else "no_facts")
        out.append({**row, "filename": names.get(v), "facts": facts.get(v, 0), "old_facts": old.get(v, 0),
                    "reason": reason})
    order = {"old_facts": 0, "no_facts": 1, "older_job": 2, "unfinished": 3}
    return sorted(out, key=lambda r: (order[r["reason"]], r["filename"] or "", r["version_id"]))


def _table(rows: list[dict[str, Any]]) -> str:
    lines = [f"{'version_id':<40} {'type':<10} {'chunks':>6} {'facts':>5} {'old':>4}  {'reason':<10} filename"]
    lines += [f"{r['version_id']:<40} {r['type'] or '-':<10} {r['chunks']:>6} {r['facts']:>5} {r['old_facts']:>4}  "
              f"{r['reason']:<10} {r['filename'] or '-'}" for r in rows]
    lines.append(f"{len(rows)} source(s) to re-extract, {sum(r['chunks'] for r in rows)} chunks in all")
    return "\n".join(lines)


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--branch", required=True, help="the user's branch id (JWT sub)")
    parser.add_argument("--version", help="the source's version_id")
    parser.add_argument("--list", action="store_true",
                        help="list the user's sources that need re-extraction, change nothing")
    parser.add_argument("--force", action="store_true",
                        help="run again even if this extractor version already finished the source")
    parser.add_argument("--dry-run", action="store_true", help="report what would run, change nothing")
    args = parser.parse_args(argv)
    if args.list:
        print(_table(await list_sources(ArcadeDBClient(), args.branch)))
        return 0
    if not args.version:
        parser.error("give --version, or --list to see which sources need it")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    result = await reextract(ArcadeDBClient(), args.branch, args.version, force=args.force, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("complete", "partial", "dry_run", "already_extracted") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
