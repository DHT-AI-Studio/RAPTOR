"""P16 against a REAL ArcadeDB: a reference text is resolved from the counts and the facts the store selects,
with the same result as scoring every fact the tenant has."""
from __future__ import annotations

import pytest
from app.models.graph_index import TemporalFactIndexRequest
from app.services import graph_indexer, searcher, temporal_backfill, temporal_match
from app.services.arcadedb_client import db_name_for
from app.temporal import reference

pytestmark = pytest.mark.asyncio

FACTS = [
    ("acq", "Google", "acquired", "Android Inc.", "2005-07", "Google acquired Android Inc. in July 2005.", "v1"),
    ("acq2", "Google", "acquired", "Android", "2005-07", "Google bought Android.", "v2"),
    ("re", "Google", "reacquired", "Motorola patents", "2012", "Google reacquired the rights.", "v1"),
    ("insta", "Facebook", "acquired", "Instagram", "2012-04", "Facebook acquired Instagram.", "v2"),
    ("ipo", "Google", "held", "its IPO.", "2004-08", "Google's IPO.' was in August 2004.", "v1"),
    ("nexus", "Google", "released", "Nexus One", "2010-01", "Google released the Nexus One.", "v1"),
    ("zh", "谷歌", "收購", "安卓", "2005-07", "谷歌在2005年收購安卓。", "v2"),
    ("zh2", "谷歌", "發布", "Pixel", "2016-10", "谷歌發布Pixel手機。", "v1"),
    ("undated", "Google", "acquired", "DeepMind", None, "Google acquired DeepMind.", "v2"),
    ("staff", "key employees", "joined", "Google", "2005-07", "Its key employees joined Google after the acquisition.", "v1"),
]
TEXTS = ["Google acquired Android", "the acquisition", "Facebook acquired Instagram", "IPO", "Nexus One",
         "谷歌收購安卓", "谷歌發布", "谷 Pixel", "購", "Google acquired DeepMind", "Google reacquired", "Microsoft", "Pixel"]


async def _tenant(client, make_db):
    branch = await make_db("ittest_p16_reference_read")
    db = db_name_for(branch)
    for fid, ent, rel, val, when, sentence, src in FACTS:
        await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
            fact_id=fid, entity=ent, relation=rel, value=val, time_start=when, time_end=when,
            source_sentence=sentence, source_version_id=src))
    # outside the candidates: retired, another timeline -- and a row written before TMP-3/TMP-4, inside them
    await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
        fact_id="gone", entity="Google", relation="acquired", value="Android", time_start="2006", time_end="2006"))
    await client.command(db, "UPDATE TemporalFact SET status = 'superseded' WHERE fact_id = 'gone'")
    await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
        fact_id="clip", entity="Google", relation="acquired", value="Android", time_start="2007", time_end="2007"))
    await client.command(db, "UPDATE TemporalFact SET timeline_id = 'media:x' WHERE fact_id = 'clip'")
    await client.command(db, "INSERT INTO TemporalFact SET fact_id = 'legacy', entity = 'Google', relation = 'acquired', "
                             "value = 'YouTube', time_start = '2006-10-01', time_end = '2006-10-31', status = 'active'")
    return db


async def _same_as_scoring_every_fact(client, db):
    every = await searcher._window_candidates(client, db, [], {}, False)
    assert "legacy" in {r["fact_id"] for r in every} and not {"gone", "clip"} & {r["fact_id"] for r in every}
    for scope in (None, frozenset({"v1"}), frozenset({"v2", "v9"}), frozenset()):
        rows = [r for r in every if scope is None or r.get("source_version_id") in scope]
        for text in TEXTS:
            read, counts = await searcher._reference_candidates(client, db, text, scope)
            want = reference.by_text(text, [(r, temporal_match.fact_domain(r, "UTC")) for r in rows])
            got = reference.by_text(text, [(r, temporal_match.fact_domain(r, "UTC")) for r in read], counts)
            assert got == want, (text, scope)
    read, _ = await searcher._reference_candidates(client, db, "Nexus One", None)
    assert [r["fact_id"] for r in read] == ["nexus"]                     # one fact read, not the tenant


async def test_counted_resolution_matches_scoring_every_fact(client, make_db):
    db = await _tenant(client, make_db)
    keyed = await client.query(db, "SELECT fact_id FROM TemporalFact WHERE ref_terms CONTAINS 'p:acqui'")
    assert {"acq", "acq2", "insta", "undated"} <= {r["fact_id"] for r in keyed}          # written with keys
    await _same_as_scoring_every_fact(client, db)                        # a fact without keys: matched by text

    stats = await temporal_backfill.backfill_database(client, db)
    assert stats.keyed == 1 and stats.unkeyed_after == 0
    await _same_as_scoring_every_fact(client, db)                        # every fact keyed: by the index
