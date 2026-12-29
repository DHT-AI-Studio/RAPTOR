"""A tenant with more facts than ArcadeDB's HTTP API returns by default (20 000): every read TKG makes gets
all of them, against a REAL ArcadeDB."""
from __future__ import annotations

import json

import pytest
from app.services import searcher, temporal_match
from app.services.arcadedb_client import db_name_for
from app.services.temporal_normalize import normalize_fact_dates
from app.temporal import reference

pytestmark = pytest.mark.asyncio

N = 20_500


async def test_reads_are_not_cut_at_twenty_thousand_rows(client, make_db):
    db = db_name_for(await make_db("ittest_large_tenant"))
    rows = [{"fact_id": f"f{i:05d}", "entity": "Acme", "entity_id": "acme", "relation": "shipped",
             "value": f"widget {i}", "status": "active", "source_sentence": f"Acme shipped widget {i}.",
             **normalize_fact_dates("2010", "2010", "UTC")} for i in range(N)]
    rows[-1].update(entity="Globex", entity_id="globex", relation="acquired", value="Initech",
                    source_sentence="Globex acquired Initech.")
    for r in rows:
        r["ref_terms"] = reference.fact_keys(r)
    for k in range(0, N, 2000):
        await client.command(db, "INSERT INTO TemporalFact CONTENT " + json.dumps(rows[k:k + 2000]))

    every = await searcher._window_candidates(client, db, [], {}, False)                  # v1, temporal-only
    assert len(every) == N
    acme = await searcher._entity_rows(client, db, ["acme"], [], {}, None)                 # v1, by entity
    assert len(acme) == N - 1

    text = "Acme shipped"                                     # every fact but one has both words
    read, counts = await searcher._reference_candidates(client, db, text, None)
    assert len(read) == N - 1 and counts == ({"acme": N - 1, "shipped": N - 1}, N)
    want = reference.by_text(text, [(r, temporal_match.fact_domain(r, "UTC")) for r in every])
    assert reference.by_text(text, [(r, temporal_match.fact_domain(r, "UTC")) for r in read], counts) == want
