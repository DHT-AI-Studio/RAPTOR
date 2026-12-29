"""P07 / §7.2: the TKG SQL prefilter is a necessary condition, checked on a REAL ArcadeDB.

Every fact on a small line -- each endpoint unknown or a known range, the end also ongoing, as a span or a
point -- is written to a real database. For every window, two-sided and one-sided, the reads tkg_search
actually runs (the temporal-only and keyword reads, and the entity read; v1 and the v2 bounded form) must
return every fact the exact Allen filter keeps, for every match mode and relation set the intersection
prefilter is used for. A prefilter that drops one true match fails here.
"""
from __future__ import annotations

from itertools import product

import pytest
from app.services import searcher, temporal_match
from app.services.arcadedb_client import db_name_for

pytestmark = pytest.mark.asyncio

TZ = "UTC"
N = 5                                                       # points 0..4 on the line
# every relation set that is read through the intersection prefilter (no before / after in it)
ACCEPTED = [temporal_match.MATCH_RELATIONS[m] for m in ("inside", "contains", "overlaps")] + \
           [frozenset(r) for r in (["meets"], ["met-by", "finishes"], ["overlaps", "overlapped-by"], ["equals"])]


def _grid() -> list[dict]:
    known = [("known", lo, hi) for lo in range(N) for hi in range(lo, N)]
    starts = [("unknown", None, None), *known]
    ends = [("unknown", None, None), *known, *[("ongoing", None, None, c) for c in range(N)]]
    rows = []
    for (ss, sl, sh), end in product(starts, ends):
        es, el, eh = end[:3]
        confirmed = end[3] if es == "ongoing" else None
        for extent in ("span", "point"):
            if extent == "point" and es == "ongoing":
                continue
            fid = f"f-{ss}{sl}{sh}-{es}{el}{eh}{confirmed}-{extent}"
            rows.append({"fact_id": fid, "s_state": ss, "s_lo": sl, "s_hi": sh, "e_state": es, "e_lo": el,
                         "e_hi": eh, "extent": extent, "confirmed_active_at": confirmed})
    return rows


async def _seed(client, make_db, name) -> tuple[str, list[dict]]:
    branch = await make_db(name)
    db = db_name_for(branch)
    rows = _grid()
    for r in rows:
        await client.command(db, "INSERT INTO TemporalFact SET fact_id = :fact_id, entity = 'X', entity_id = 'e1', "
                                 "relation = 'r', value = 'v', status = 'active', timeline_id = 'world', "
                                 "s_state = :s_state, s_lo = :s_lo, s_hi = :s_hi, e_state = :e_state, e_lo = :e_lo, "
                                 "e_hi = :e_hi, extent = :extent, confirmed_active_at = :confirmed_active_at",
                             params=r)
    return db, rows


def _windows():
    return [(w0, w1) for w0 in range(N) for w1 in range(w0, N)] + \
           [(w0, None) for w0 in range(N)] + [(None, w1) for w1 in range(N)]


def _clauses(w0, w1):
    """_intersection_window's clauses and params for a window given directly in ms."""
    clauses, _ = searcher._intersection_window("2010", "2010", TZ)
    use = [c for c in clauses if (":te_ms" in c and w1 is not None) or (":ts_after_ms" in c and w0 is not None)]
    params = {k: v for k, v in (("te_ms", w1), ("ts_after_ms", None if w0 is None else w0 - 1)) if v is not None}
    return use, params


async def test_intersection_prefilter_never_drops_a_true_match(client, make_db):
    db, rows = await _seed(client, make_db, "ittest_tmp9_prefilter")
    checked = 0
    for w0, w1 in _windows():
        clauses, params = _clauses(w0, w1)
        reads = {
            "window": await searcher._window_candidates(client, db, clauses, params, False, True),
            "window_v2": await searcher._window_candidates(
                client, db, clauses, params, False, True, searcher._Scan(None, len(rows) + 1, TZ)),
            "entity": await searcher._entity_rows(client, db, ["e1"], clauses, params, None),
            "entity_v2": await searcher._entity_rows(
                client, db, ["e1"], clauses, params, searcher._Scan(None, len(rows) + 1, TZ)),
        }
        read_ids = {name: {r["fact_id"] for r in got} for name, got in reads.items()}
        for accepted, row in product(ACCEPTED, rows):
            keep, _ = temporal_match.judge(row, w0, w1, accepted, "possible", TZ)
            if not keep:
                continue
            for name, ids in read_ids.items():
                assert row["fact_id"] in ids, (name, sorted(accepted), (w0, w1), row)
            checked += 1
    assert checked > 5_000                                   # the grid really exercises the filter


async def test_the_grid_has_ongoing_and_point_matches(client, make_db):
    """Guard on the fixture itself: ongoing ends and points are among the true matches checked above."""
    rows = _grid()
    kept = [r for r in rows if temporal_match.judge(r, 1, 3, temporal_match.MATCH_RELATIONS["overlaps"],
                                                    "possible", TZ)[0]]
    assert any(r["e_state"] == "ongoing" for r in kept) and any(r["extent"] == "point" for r in kept)
    assert any(r["s_state"] == "unknown" for r in kept) and any(r["e_state"] == "unknown" for r in kept)


async def test_relation_sets_with_before_or_after_read_without_a_window_predicate(client, make_db):
    """Before/after have no necessary intersection predicate: such a set reads every candidate."""
    db, rows = await _seed(client, make_db, "ittest_tmp9_prefilter_after")
    read = {r["fact_id"] for r in await searcher._window_candidates(client, db, [], {}, False, False)}
    for accepted in (frozenset({"after"}), frozenset({"before", "meets"}), frozenset({"met-by", "after"})):
        assert not temporal_match.needs_intersection(accepted)
        for (w0, w1), row in product(_windows(), rows):
            if temporal_match.judge(row, w0, w1, accepted, "possible", TZ)[0]:
                assert row["fact_id"] in read, (sorted(accepted), (w0, w1), row)


YEARS = range(2008, 2013)


async def test_rows_not_normalised_yet_pass_the_prefilter_too(client, make_db):
    """Before the TMP-3 backfill reaches them, rows hold only date strings (no states, no timeline):
    the prefilter must still keep every one the exact filter keeps, next to normalised rows."""
    from app.models.graph_index import TemporalFactIndexRequest
    from app.services import graph_indexer
    branch = await make_db("ittest_tmp9_prefilter_legacy")
    db = db_name_for(branch)
    spans = [(str(a), str(b)) for a in YEARS for b in YEARS if a <= b] + \
            [(str(a), None) for a in YEARS] + [(None, str(b)) for b in YEARS]
    for i, (ts, te) in enumerate(spans):
        await client.command(db, "INSERT INTO TemporalFact SET fact_id = :f, entity = 'X', entity_id = 'e1', "
                                 "relation = 'r', value = 'v', status = 'active', time_start = :ts, time_end = :te",
                             params={"f": f"legacy{i}", "ts": ts, "te": te})
        await graph_indexer.index_temporal_fact(client, branch, TemporalFactIndexRequest(
            fact_id=f"norm{i}", entity="X", entity_id="e1", relation="r", value="v", time_start=ts, time_end=te))
    rows = [r for r in await client.query(db, f"SELECT {searcher._FACT_COLUMNS} FROM TemporalFact")]
    assert sum(r.get("s_state") is None for r in rows) == len(spans)          # really not normalised
    checked = 0
    for ws, we in [(str(a), str(b)) for a in YEARS for b in YEARS if a <= b] + \
                  [(str(a), None) for a in YEARS] + [(None, str(b)) for b in YEARS]:
        clauses, params = searcher._intersection_window(ws, we, TZ)
        w0, w1 = temporal_match.window_ms(ws, we, TZ)
        ids = {r["fact_id"] for r in await searcher._window_candidates(client, db, clauses, params, False, True)}
        ids_v2 = {r["fact_id"] for r in await searcher._window_candidates(
            client, db, clauses, params, False, True, searcher._Scan(None, 10_000, TZ))}
        entity = {r["fact_id"] for r in await searcher._entity_rows(client, db, ["e1"], clauses, params, None)}
        for accepted, row in product(ACCEPTED, rows):
            if temporal_match.judge(row, w0, w1, accepted, "possible", TZ)[0]:
                assert row["fact_id"] in ids and row["fact_id"] in ids_v2 and row["fact_id"] in entity, \
                    (sorted(accepted), (ws, we), row["fact_id"])
                checked += 1
    assert checked > 1_000
