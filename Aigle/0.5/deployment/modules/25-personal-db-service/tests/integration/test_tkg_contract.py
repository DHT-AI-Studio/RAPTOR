"""P08 / P09 against a REAL ArcadeDB: TKG contract v2 pages an entity's whole result (v1 does not change),
ranks by relevance over every match, refuses unsupported fields with a structured 400, and capabilities
answers over HTTP."""
from __future__ import annotations

import httpx
import pytest
from app.models.graph_index import EntityIndexRequest, TemporalFactIndexRequest
from app.models.graph_search import TKGRequest
from app.services import graph_indexer, searcher
from app.services.arcadedb_client import db_name_for

pytestmark = pytest.mark.asyncio

YEARS = range(2001, 2008)                                  # seven Android facts


async def _corpus(client, make_db, name):
    branch = await make_db(name)
    for eid, n in [("e1", "Android"), ("e2", "Nexus"), ("e3", "Pixel")]:
        await graph_indexer.index_entity(client, branch, EntityIndexRequest(entity_id=eid, name=n, type="PRODUCT"))
    for y in YEARS:
        await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
            fact_id=f"a{y}", entity="Android", entity_id="e1", relation="released", value=f"version {y}",
            time_start=str(y), time_end=str(y), source_sentence=f"Android released version {y}."))
    await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
        fact_id="n2002", entity="Nexus", entity_id="e2", relation="shipped", value="with Android",
        time_start="2002", time_end="2002", source_sentence="Nexus shipped with Android."))
    return branch


async def test_v1_is_unchanged_v2_pages_the_whole_result(client, make_db):
    branch = await _corpus(client, make_db, "ittest_p08_pages")
    v1 = await searcher.tkg_search(client, branch, TKGRequest(query="Android", entity="Android", limit=3,
                                                               score_threshold=0))
    assert (v1.version, v1.cursor, v1.total) == (1, None, None)
    assert {f"a{y}" for y in YEARS} <= {f["fact_id"] for f in v1.temporal_facts}   # entity facts uncapped, as before

    req, seen, pages = TKGRequest(query="Android", entity="Android", limit=3, score_threshold=0, version=2), [], 0
    while True:
        resp = await searcher.tkg_search(client, branch, req)
        pages += 1
        seen += [f["fact_id"] for f in resp.temporal_facts]
        assert len(resp.temporal_facts) <= 3 and resp.complete == (resp.cursor is None)
        if resp.cursor is None:
            break
        req = req.model_copy(update={"cursor": resp.cursor})
    assert seen == ["a2001", "a2002", "n2002", "a2003", "a2004", "a2005", "a2006", "a2007"]   # mentions included
    assert (pages, resp.total, resp.version, resp.sort) == (3, 8, 2, "time")
    assert resp.temporal_facts[-1]["source_sentence"] == "Android released version 2007."   # evidence travels


async def test_v2_relevance_and_window(client, make_db):
    branch = await _corpus(client, make_db, "ittest_p08_relevance")
    resp = await searcher.tkg_search(client, branch, TKGRequest(
        query="Nexus shipped", keywords=["Android"], limit=2, score_threshold=0, version=2, sort="relevance",
        window={"start": "2002", "end": "2002"}, match="overlaps"))
    assert [f["fact_id"] for f in resp.temporal_facts] == ["n2002", "a2002"] and resp.complete


async def test_v2_refusals_are_structured_400s(client, make_db):
    from app.main import app
    branch = await _corpus(client, make_db, "ittest_p09_refuse")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
        r = await http.post("/personal/search/tkg", headers={"X-Branch-ID": branch},
                            json={"query": "Android", "version": 2, "as_of": "next week"})
        assert r.status_code == 400 and r.json()["detail"]["error"] == "INVALID_AS_OF"
        r = await http.post("/personal/search/tkg", headers={"X-Branch-ID": branch},
                            json={"query": "Android", "version": 2, "as_of": "2026-01-01T00:00:00Z"})
        assert r.status_code == 200 and r.json()["as_of"] == "2026-01-01T00:00:00.000Z"   # P10: served, echoed
        r = await http.post("/personal/search/tkg", headers={"X-Branch-ID": branch},
                            json={"query": "Android", "as_of": "2026-01-01"})               # v1: ignored
        assert r.status_code == 200 and r.json()["as_of"] is None
        r = await http.post("/personal/search/tkg", headers={"X-Branch-ID": branch},
                            json={"query": "Android", "version": 2, "reference": {"text": "x"}})
        assert r.status_code == 400 and r.json()["detail"]["error"] == "INCOMPLETE_REFERENCE"   # P16
        caps = (await http.get("/personal/temporal/capabilities")).json()
        assert caps["contract_versions"] == [1, 2] and caps["tkg"]["unsupported"] == []


# ---------------------------------------------------------------- P08 execution budget

async def _many(client, make_db, name):
    """Twelve dated facts (three on one day, at different times), two undated, two outside 2010."""
    branch = await make_db(name)
    await graph_indexer.index_entity(client, branch, EntityIndexRequest(entity_id="e1", name="Android", type="PRODUCT"))
    days = [f"2010-{m:02d}-01" for m in range(1, 10)] + ["2010-11-05T18:00:00", "2010-11-05T09:00:00",
                                                          "2010-11-05T12:30:00"]
    facts = [(f"d{i:02d}", day, day) for i, day in enumerate(days)] + \
            [("u1", None, "2010-12-01"), ("u2", None, "2010-12-02"), ("old", "2005", "2005"), ("new", "2015", "2015")]
    for fid, ts, te in facts:
        await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
            fact_id=fid, entity="Android", entity_id="e1", relation="released", value=f"build {fid}",
            time_start=ts, time_end=te, source_sentence=f"Android released build {fid}."))
    return branch


async def _pages(client, branch, req):
    seen, pages = [], []
    while True:
        resp = await searcher.tkg_search(client, branch, req)
        seen += [f["fact_id"] for f in resp.temporal_facts]
        pages.append(resp)
        assert resp.complete == (resp.cursor is None)
        if resp.cursor is None:
            return seen, pages
        req = req.model_copy(update={"cursor": resp.cursor})


@pytest.mark.parametrize("kw", [{}, {"entity": "Android"}, {"keywords": ["Android"]}],
                         ids=["temporal", "entity", "keywords"])
async def test_a_budget_cut_read_is_continued_not_reported_complete(client, make_db, monkeypatch, kw):
    branch = await _many(client, make_db, f"ittest_tmp9_budget_{'_'.join(kw) or 'temporal'}")
    req = TKGRequest(query="Android 2010", version=2, window={"start": "2010", "end": "2010"}, match="overlaps",
                     limit=4, score_threshold=0, **kw)
    whole, _ = await _pages(client, branch, req)
    assert whole[9:12] == ["d10", "d11", "d09"] and whole[-2:] == ["u1", "u2"]    # one day by clock; undated last

    from app.core.config import settings
    monkeypatch.setattr(settings, "tkg_candidate_budget", 3)
    cut, pages = await _pages(client, branch, req)
    assert cut == whole                                       # every match once, in the same order
    assert any(p.total is None and not p.complete for p in pages)              # a cut read never says complete
    assert pages[-1].complete and pages[-1].cursor is None and pages[-1].total == len(whole) == 14


async def test_relevance_under_a_budget_ranks_each_slice_and_misses_nothing(client, make_db, monkeypatch):
    branch = await _many(client, make_db, "ittest_tmp9_budget_relevance")
    from app.core.config import settings
    monkeypatch.setattr(settings, "tkg_candidate_budget", 5)
    req = TKGRequest(query="build d08", version=2, sort="relevance", window={"start": "2010", "end": "2010"},
                     match="overlaps", limit=2, score_threshold=0)
    seen, pages = await _pages(client, branch, req)
    assert sorted(seen) == sorted({*seen}) and len(seen) == 14                  # no fact lost or repeated
    assert not pages[0].complete and pages[0].total is None and pages[-1].total == 14


# ---------------------------------------------------------------- P10 the contract end to end

async def test_an_ongoing_fact_is_stored_and_returned_with_its_interval_and_provenance(client, make_db):
    branch = await make_db("ittest_p10_ongoing")
    await graph_indexer.index_entity(client, branch, EntityIndexRequest(entity_id="e1", name="Alice", type="PERSON"))
    await client.command(db_name_for(branch), "INSERT INTO Chunk SET chunk_id = 'c1', text = :t, status = 'active', "
                         "page_numbers = [3]", params={"t": "Since 2019 Alice has worked at Acme."})
    await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
        fact_id="f1", entity="Alice", entity_id="e1", relation="works at", value="Acme", time_start="2019",
        end_state="ongoing", confirmed_active_at="2024-06-01T00:00:00Z", chunk_id="c1", source_version_id="v1",
        media_start_ms=1000, media_end_ms=4000))
    resp = await searcher.tkg_search(client, branch, TKGRequest(
        query="Alice", entity="Alice", score_threshold=0, version=2, as_of="2025-01-01T00:00:00Z",
        window={"start": "2020", "end": "2020"}, match="any"))
    assert resp.as_of == "2025-01-01T00:00:00.000Z"
    fact = next(f for f in resp.temporal_facts if f["fact_id"] == "f1")
    assert fact["interval"]["start"]["state"] == "known"
    assert fact["interval"]["end"] == {"state": "ongoing", "confirmed_active_at": "2024-06-01T00:00:00.000Z"}
    assert fact["interval"]["timeline_id"] == "world"
    assert fact["provenance"] == {"source_version_id": "v1", "chunk_id": "c1", "page": 3, "media_ms": [1000, 4000],
                                  "anchor": None}
    assert "contains" in fact["allen"]["vs_window"]           # ongoing to at least mid-2024 contains 2020

    v1 = await searcher.tkg_search(client, branch, TKGRequest(query="Alice", entity="Alice", score_threshold=0))
    assert "interval" not in v1.temporal_facts[0] and v1.as_of is None          # v1 unchanged
