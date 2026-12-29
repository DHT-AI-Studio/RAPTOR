"""Re-extracting a source from its stored Chunks against a real ArcadeDB (skips if unreachable).

The model is a stub; the Chunk rows, the job, the fact writes and the replacement of older facts are real.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.models.graph_index import TemporalFactIndexRequest
from app.models.index import ChunkIndexRequest
from app.services import graph_indexer, indexer, temporal_jobs
from app.services.arcadedb_client import db_name_for
from app.services.temporal_reextract import list_sources, reextract

from tests.integration.conftest import fake_vector

pytestmark = pytest.mark.asyncio

_FIXTURE = Path(__file__).parents[1] / "unit" / "fixtures" / "android_history_segments.json"
_ANDROID = json.loads(_FIXTURE.read_text(encoding="utf-8"))["segments"][:4]
_FOUNDED = {"facts": [{"entity": "Andy Rubin", "relation": "founded", "value": "Android Inc.",
                       "date_text": "October 2003", "extent": "point", "confidence": 0.9}]}


def _wrapped(text: str) -> str:
    return f"[FILENAME] android_history.txt [/FILENAME]\n[CONTEXT] A history written in 2024. [/CONTEXT]\n[CHUNK] {text} [/CHUNK]"


@pytest.fixture
def model(monkeypatch):
    """Answers the segment that holds "October 2003" with one fact, every other with none; records what it read."""
    seen: list[str] = []

    async def call(messages):
        text = messages[-1]["content"]
        seen.append(text)
        return _FOUNDED if "October 2003" in text and "<<<SEGMENT>>>" in text else {"facts": []}

    monkeypatch.setattr(temporal_jobs, "call_model", call)
    return seen


async def _stored_source(client, branch: str, version: str) -> None:
    """A document indexed the way Module 12 sends it -- wrapped chunks plus a summary -- with no job, and a fact
    the retired video path left on it."""
    for i, s in enumerate(_ANDROID):
        await indexer.index_chunk(client, branch, ChunkIndexRequest(
            chunk_id=f"{version}-{s['chunk_id']}", type="documents", embedding_type="text", embedding=fake_vector(s["text"]),
            text=_wrapped(s["text"]), version_id=version, chunk_index=i))
    await indexer.index_chunk(client, branch, ChunkIndexRequest(
        chunk_id=f"{version}-summary", type="documents", embedding_type="summary", embedding=fake_vector("summary"),
        summary="A summary dated 1999.", version_id=version))
    await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
        fact_id=f"tf-legacy-{version}", entity="Android", relation="ACQUIRED_BY", value="Google", time_start="2005-01-01",
        source_version_id=version))


async def _facts(client, db: str, version: str) -> list[dict]:
    return await client.query(db, "SELECT FROM TemporalFact WHERE source_version_id = :v "
                                  "AND (derived IS NULL OR derived = false) ORDER BY fact_id", params={"v": version})


async def test_a_source_is_re_extracted_from_its_stored_chunks(client, make_db, model):
    branch = await make_db("ittest_reextract")
    db = db_name_for(branch)
    await _stored_source(client, branch, "v1")

    result = await reextract(client, branch, "v1")
    assert (result["status"], result["segments"], result["facts_before"]) == ("complete", 4, 1)
    assert not any("[CONTEXT]" in t or "written in 2024" in t or "1999" in t for t in model)  # evidence only

    facts = await _facts(client, db, "v1")
    assert "tf-legacy-v1" not in {f["fact_id"] for f in facts}
    assert any(f["entity"] == "Andy Rubin" for f in facts)
    [stored] = [r["text"] for r in await client.query(db, "SELECT text FROM Chunk WHERE version_id = 'v1'")
                if "October 2003" in (r.get("text") or "")]
    for f in (f for f in facts if f["date_text"] == "October 2003"):
        start, end = json.loads(f["evidence_offsets"])["date"]
        assert stored[start:end] == "October 2003"               # offsets point into the stored Chunk.text


async def test_a_finished_source_is_left_alone_unless_forced(client, make_db, model):
    branch = await make_db("ittest_reextract_force")
    db = db_name_for(branch)
    await _stored_source(client, branch, "v1")
    assert (await reextract(client, branch, "v1"))["status"] == "complete"
    calls = len(model)

    again = await reextract(client, branch, "v1")
    assert (again["status"], again["job_before"], len(model)) == ("already_extracted", "complete", calls)

    forced = await reextract(client, branch, "v1", force=True)
    assert forced["status"] == "complete" and len(model) == 2 * calls
    assert len(await client.query(db, "SELECT FROM TemporalJob WHERE source_version_id = 'v1'")) == 1


async def test_a_dry_run_changes_nothing(client, make_db, model):
    branch = await make_db("ittest_reextract_dry")
    db = db_name_for(branch)
    await _stored_source(client, branch, "v1")
    result = await reextract(client, branch, "v1", dry_run=True)
    assert (result["status"], result["segments"], result["job_before"]) == ("dry_run", 4, None)
    assert model == []
    assert [f["fact_id"] for f in await _facts(client, db, "v1")] == ["tf-legacy-v1"]


async def test_an_archived_or_unknown_source_is_not_run(client, make_db, model):
    branch = await make_db("ittest_reextract_inactive")
    await _stored_source(client, branch, "v1")
    await indexer.set_status_by_version(client, branch, "v1", "archived")
    assert (await reextract(client, branch, "v1"))["status"] == "not_active"
    assert (await reextract(client, branch, "nope"))["status"] == "not_active"
    assert model == []


async def test_the_list_shows_what_still_needs_a_pass_and_why(client, make_db, model):
    branch = await make_db("ittest_reextract_list")
    for v in ("v-old", "v-done", "v-archived"):
        await _stored_source(client, branch, v)
    await indexer.index_chunk(client, branch, ChunkIndexRequest(
        chunk_id="m0", type="videos", embedding_type="text", embedding=fake_vector("m0"),
        text="asr:{hello}", version_id="v-new"))
    await indexer.set_status_by_version(client, branch, "v-archived", "archived")
    assert (await reextract(client, branch, "v-done"))["status"] == "complete"
    calls = len(model)

    rows = await list_sources(client, branch)
    assert [(r["version_id"], r["reason"], r["type"], r["chunks"], r["old_facts"]) for r in rows] == [
        ("v-old", "old_facts", "documents", 4, 1), ("v-new", "no_facts", "videos", 1, 0)]
    assert len(model) == calls                                       # listing runs nothing
