"""Per-user hybrid / vector / BM25 search over ArcadeDB (PA-6, unified `Chunk`
+ Source). Mirrors Module 17's search contract but scoped to one user's
ArcadeDB database.

`Chunk` holds per-item/per-segment content across all four media types, so a
single query covers everything and `type` (+ `embedding_type`, filename,
source, speaker) filters narrow it. Whole-asset summaries (previously a fake
"summary" Chunk row with no start_sec/end_sec) live on `Source` instead now,
matching Module 20's Source.summary -- see indexer.index_source_summary().
Every query here runs against both and merges the results, so this remains a
drop-in match for Module 17's own results, which do include summary-level
hits in the same list.

Verified ArcadeDB templates:
  dense  : vectorNeighbors('Chunk[embedding]'|'Source[embedding]', :qvec, k) -> rows w/ distance
  bm25   : WHERE SEARCH_INDEX('Chunk[text]'|'Source[summary]',:q)=true, real $score --
         except for a lone-CJK-character query, which falls back to a plain
         `field LIKE :q` scan (see _bm25_condition): CJKAnalyzer's bigram
         index structurally cannot match a single character (confirmed live),
         and ArcadeDB's METADATA has no outputUnigrams-equivalent to fix that
         at the index level (confirmed against a live error listing every
         supported FULL_TEXT metadata key, and the official docs).
  hybrid : vector.fuse(<dense rows>, <bm25 rows>, {'fusion':'RRF','limit':k}),
         run once per vertex type, concatenated and handed to one cross-
         encoder rerank pass (see reranker.py) — self-contained, does not
         depend on module 17.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
import re
import time

from app.core.config import settings
from app.models.graph_search import (
    GraphEdge,
    GraphRAGRequest,
    GraphRAGResponse,
    GraphSearchRequest,
    GraphSearchResponse,
    TKGRequest,
    TKGResponse,
)
from app.models.search import SearchRequest, SearchResponse, SearchResult
from app.services import graph_query, temporal_match
from app.services.arcadedb_client import ArcadeDBClient, db_name_for
from app.services.embedder import embed_texts
from app.services.indexer import DatabaseNotInitializedError
from app.services.reranker import rerank
from app.services.temporal_normalize import (
    WORLD_TIMELINE,
    DateParseError,
    describe_confirmation,
    describe_dates,
    parse_bound,
)
from app.temporal import claims as claims_mod
from app.temporal import contract, reference

logger = logging.getLogger("personal_db.searcher")

_PAYLOAD = ("chunk_id, type, embedding_type, text, summary, filename, source, "
            "asset_path, version_id, status, start_sec, end_sec, speaker, "
            "chunk_index, pii_flag")
_DROP = {"@rid", "@type", "@cat", "@props", "distance", "score", "embedding",
         "sparse_indices", "sparse_weights"}
# text (chunked media) covers the per-segment/per-item content; whole-asset
# summaries used to be faked as a same-table "summary" Chunk row (no
# start_sec/end_sec) so this one SEARCH_INDEX on Chunk covered both -- now
# summary lives on Source instead (indexer.index_source_summary()), queried
# separately below and merged into the same result list, so this only needs
# `text` any more.
# Source's own payload shaped to match _PAYLOAD's Chunk columns as closely as
# possible (embedding_type/type synthesized since Source has no such
# columns of its own) so a caller can't tell from the payload shape alone
# whether a hit came from a Chunk or a Source -- same reasoning as the
# GraphRAG/TKG field-parity work.
_SOURCE_PAYLOAD = ("version_id, summary, filename, asset_path, "
                   "media_type AS type, 'summary' AS embedding_type")


def _single_cjk_char(query: str) -> str | None:
    """Returns the query's lone CJK character when its CJK run is exactly one
    character, else None -- mirrors graph_query._cjk_phrases()'s own
    unigram-fallback condition exactly. A lone CJK character produces no
    bigrams for a CJKAnalyzer-backed FULL_TEXT index to match against:
    confirmed live (SEARCH_INDEX on a single character always returns zero
    rows) and confirmed ArcadeDB has no way to fix this at the index level
    (no outputUnigrams-equivalent METADATA key -- checked against both a
    live error message listing every supported FULL_TEXT metadata key and
    the official docs).

    Returns the character itself, not just a bool: this file's callers (via
    pipeline.py's BM25SearchRequest(query=question, ...)) often pass a whole
    natural-language question, not a bare keyword -- e.g. "who is 狗
    associated with?". A LIKE pattern built from that entire sentence would
    essentially never match anything indexed; only the single CJK character
    should go into the pattern. Confirmed live this was a real, not
    theoretical, bug: a bare "狗" query matched fine, the identical entity
    embedded in an English sentence did not, until this returned just the
    character instead of the caller re-using the full query string."""
    cjk_run = "".join(c for c in query if graph_query._is_cjk(c))
    return cjk_run if len(cjk_run) == 1 else None


def _bm25_condition(vertex_type: str, field: str, query: str, param: str, params: dict) -> str:
    """SEARCH_INDEX normally; a plain substring LIKE for a lone-CJK-character
    query instead, since SEARCH_INDEX can never match one (see
    _single_cjk_char). Sets params[param] to whichever value the chosen
    condition needs (the single CJK character for LIKE, raw query for
    SEARCH_INDEX)."""
    single_char = _single_cjk_char(query)
    if single_char is not None:
        params[param] = f"%{single_char}%"
        return f"{field} LIKE :{param}"
    params[param] = query
    return f"SEARCH_INDEX('{vertex_type}[{field}]', :{param}) = true"


def _include_source(req: SearchRequest) -> bool:
    """Whether the Source-side query should run at all. Source's payload
    always carries a synthesized, literal embedding_type='summary' (Source
    has no such column of its own -- see _SOURCE_PAYLOAD), so a caller who
    explicitly asked for embedding_type="text" (or anything else that isn't
    "summary") means "no summaries" and Source has nothing else to offer;
    running the query and then filtering its results out in Python would
    waste a round-trip for a result set guaranteed to always be discarded."""
    return req.embedding_type is None or req.embedding_type == "summary"


def _include_chunk(req: SearchRequest) -> bool:
    """Symmetric to _include_source(): a caller who explicitly asked for
    embedding_type="summary" wants Source's content, and Chunk has none of
    its own any more -- summary is no longer written there (the Source-
    summary migration), and old pre-migration summary Chunks are not kept
    around, so there is nothing on the Chunk side for a summary-only
    request to ever find. Unlike _include_source(), this used to stay
    unconditional deliberately for backward compatibility with legacy
    summary Chunks; dropped now that old data isn't being kept."""
    return req.embedding_type is None or req.embedding_type == "text"


def _source_filters(req: SearchRequest, params: dict) -> str:
    """Subset of _filters() that actually applies to Source -- Source has no
    speaker/source/start_sec columns, so those filters simply don't narrow
    the Source side (they still narrow the Chunk side as before), not an
    error and not silently wrong: a filter that names a Chunk-only concept
    has nothing to exclude on Source in the first place. status DOES apply
    (Source.status exists and is now actually written by
    set_status_by_version()) -- same active-by-default reasoning as
    _filters()."""
    clauses = []
    if req.type is not None:
        val = req.type
        clauses.append("media_type IN :sf_type" if isinstance(val, list) else "media_type = :sf_type")
        params["sf_type"] = val
    if req.filename is not None:
        val = req.filename
        clauses.append("filename IN :sf_filename" if isinstance(val, list) else "filename = :sf_filename")
        params["sf_filename"] = val
    if req.version_id is not None:
        val = req.version_id
        clauses.append("version_id IN :sf_version_id" if isinstance(val, list) else "version_id = :sf_version_id")
        params["sf_version_id"] = val
    clauses.append("status = :sf_status")
    params["sf_status"] = req.status if req.status is not None else "active"
    # CM-5 / VIE01-408: 'flagged' (pending) and 'removed' (confirmed violation)
    # both stay excluded; 'cleared' (false positive) and null (never flagged)
    # both pass. Not "NOT IN (...)" -- same ArcadeDB 26.6 bug as
    # identity_store.py's list_identities() comment: that construct answers
    # with no rows at all.
    if not req.include_flagged:
        clauses.append("(review_status IS NULL OR (review_status != 'flagged' AND review_status != 'removed'))")
    return " AND ".join(clauses)


async def _ensure_ready(client: ArcadeDBClient, branch_id: str) -> str:
    db = db_name_for(branch_id)
    if not await client.database_exists(db):
        raise DatabaseNotInitializedError(
            "Personal database not initialized. Call POST /internal/db/init first.")
    return db


async def _rid_filter_matches(client: ArcadeDBClient, db: str, vertex_type: str,
                               where: str, params: dict) -> bool:
    """True if at least one `vertex_type` row satisfies `where`.

    vectorNeighbors()'s `filter` option takes a RID subquery
    (`(SELECT @rid AS rid FROM ... WHERE ...).rid`) -- confirmed live that
    when that subquery is legitimately empty (the filter combination matches
    zero rows, e.g. type=["audios"] for a user with no audio content at all),
    ArcadeDB treats the empty RID list as "no filter" rather than "match
    nothing" and vectorNeighbors returns unfiltered neighbors instead. Plain
    SQL WHERE (bm25_search(), and the BM25 half of hybrid_search()'s fuse())
    doesn't have this problem -- only call sites that build a vectorNeighbors
    filter subquery need this pre-check, to skip that call entirely rather
    than let an empty filter silently leak every vertex regardless of it."""
    rows = await client.query(db, f"SELECT @rid FROM {vertex_type} WHERE {where} LIMIT 1", params=params)  # nosec B608 -- vertex_type is always "Chunk"/"Source" literals at call sites; where comes from _filters()/_source_filters(), fixed fragments + params
    return bool(rows)


def _filters(req: SearchRequest, params: dict) -> str:
    """WHERE fragment (no leading keyword) from the optional filters."""
    clauses = []
    for field in ("type", "filename", "speaker", "version_id"):
        val = getattr(req, field, None)
        if val is not None:
            clauses.append(f"{field} IN :f_{field}" if isinstance(val, list) else f"{field} = :f_{field}")
            params[f"f_{field}"] = val
    for field in ("source", "embedding_type"):
        val = getattr(req, field, None)
        if val is not None:
            clauses.append(f"{field} = :f_{field}")
            params[f"f_{field}"] = val
    # Default to active-only, matching Module 17's own read-side filter
    # (qdrant_service.py/opensearch_service.py: status == "active" unless
    # explicitly overridden) -- now that Module 04's search_sync can archive
    # a version (set_status_by_version()), search needs to actually respect
    # that instead of still surfacing archived content. An explicit
    # req.status (including "archived", for a caller that wants it) always
    # wins over this default.
    clauses.append("status = :f_status")
    params["f_status"] = req.status if req.status is not None else "active"
    # CM-5 / VIE01-408: exclude anything still 'flagged' (pending review) or
    # confirmed 'removed' by default -- null/absent (never flagged) and
    # 'cleared' (reviewed, false positive) both pass. An explicit
    # req.include_flagged=True (admin override) always wins over this default,
    # same precedence pattern as req.status above. Not "NOT IN (...)" -- same
    # ArcadeDB 26.6 bug as identity_store.py's list_identities() comment.
    if not req.include_flagged:
        clauses.append("(review_status IS NULL OR (review_status != 'flagged' AND review_status != 'removed'))")
    return " AND ".join(clauses)


def _results(rows, rank_score: bool) -> list[SearchResult]:
    out = []
    for i, r in enumerate(rows):
        # chunk_id first -- @rid is ArcadeDB's internal row position, not a
        # stable public identifier (unlike Module 17's Qdrant/OpenSearch UUID
        # chunk ids); every other Module 25 surface (matched_moments,
        # citations, get_moment_subgraph) already keys moments by chunk_id.
        # version_id next -- a Source-origin row (whole-asset summary) has no
        # chunk_id at all any more, so this is its only stable identifier.
        rid = r.get("chunk_id") or r.get("version_id") or r.get("@rid") or ""
        if "distance" in r and r["distance"] is not None:
            score = 1.0 - float(r["distance"])
        elif r.get("score") is not None:
            # Real BM25 score ($score AS score in the SQL) -- needed whenever
            # Chunk and Source rows get merged into one ranked list, since
            # two independently-computed 1/(i+1) position ranks from two
            # different queries aren't comparable to each other.
            score = float(r["score"])
        elif rank_score:
            score = 1.0 / (i + 1)
        else:
            score = 0.0
        payload = {k: v for k, v in r.items() if k not in _DROP}
        # Module 17 parity: start_time/end_time as strings, not start_sec/end_sec floats.
        start_sec = payload.pop("start_sec", None)
        end_sec = payload.pop("end_sec", None)
        if start_sec is not None:
            payload["start_time"] = str(start_sec)
        if end_sec is not None:
            payload["end_time"] = str(end_sec)
        # GD-6 / VIE01-251: a chunk flagged at ingestion is annotated, never
        # blocked -- the content is returned as usual.
        if payload.pop("pii_flag", None) is True:
            payload["pii_warning"] = True
        out.append(SearchResult(id=str(rid), score=round(score, 6), payload=payload))
    return out


async def vector_search(client: ArcadeDBClient, branch_id: str, req: SearchRequest) -> SearchResponse:
    t0 = time.perf_counter()
    db = await _ensure_ready(client, branch_id)
    te = time.perf_counter()
    qvec = (await embed_texts([req.query]))[0]
    embed_sec = time.perf_counter() - te
    # Filters (status='active' by default, plus type/filename/etc.) are pushed
    # into vectorNeighbors' own `filter` option -- a RID list from a subquery,
    # confirmed live this ArcadeDB version accepts (must be `.rid` off a
    # `SELECT @rid AS rid ...` projection; a bare `SELECT @rid FROM ...` or
    # `SELECT FROM ...` both error with "must contain RIDs, got: ResultInternal").
    # Previously the filter was a post-filter applied *after* vectorNeighbors
    # already picked its top_k -- an archived Chunk within true vector
    # distance of the query could occupy one of those top_k slots and get
    # discarded afterward, silently shrinking the result count below top_k
    # even when a further-but-still-active real match existed just outside
    # the raw (unfiltered) top_k cutoff. Pushing the filter into the ANN
    # search itself means top_k candidates are already all valid.
    #
    # A legitimately-empty filter (e.g. type=["audios"] for a user with no
    # audio content) needs its own guard -- see _rid_filter_matches()'s
    # docstring for why an empty RID subquery isn't safe to hand straight to
    # vectorNeighbors.
    filter_params: dict = {}
    where = _filters(req, filter_params)
    src_filter_params: dict = {}
    src_where = _source_filters(req, src_filter_params)

    tq = time.perf_counter()
    rows: list = []
    if _include_chunk(req) and await _rid_filter_matches(client, db, "Chunk", where, filter_params):
        params = {"qvec": qvec, **filter_params}
        sql = (f"SELECT {_PAYLOAD}, @rid, distance "  # nosec B608 -- _PAYLOAD is a fixed constant, req.top_k is a typed Pydantic int, where is from _filters()
               f"FROM (SELECT expand(vectorNeighbors('Chunk[embedding]', :qvec, {req.top_k}, "
               f"{{'filter': (SELECT @rid AS rid FROM Chunk WHERE {where}).rid}})))")
        rows = await client.query(db, sql, params=params)
    src_rows: list = []
    if _include_source(req) and await _rid_filter_matches(client, db, "Source", src_where, src_filter_params):
        src_params = {"qvec": qvec, **src_filter_params}
        src_sql = (f"SELECT {_SOURCE_PAYLOAD}, @rid, distance "  # nosec B608 -- _SOURCE_PAYLOAD is a fixed constant, req.top_k is a typed Pydantic int, src_where is from _source_filters()
                  f"FROM (SELECT expand(vectorNeighbors('Source[embedding]', :qvec, {req.top_k}, "
                  f"{{'filter': (SELECT @rid AS rid FROM Source WHERE {src_where}).rid}})))")
        src_rows = await client.query(db, src_sql, params=src_params)
    vector_sec = time.perf_counter() - tq
    merged = sorted(_results(rows + src_rows, rank_score=False), key=lambda r: r.score, reverse=True)
    return SearchResponse(results=merged[:req.top_k],
                          timing={"total_sec": round(time.perf_counter() - t0, 6),
                                  "embed_sec": round(embed_sec, 6), "vector_sec": round(vector_sec, 6)})


async def bm25_search(client: ArcadeDBClient, branch_id: str, req: SearchRequest) -> SearchResponse:
    t0 = time.perf_counter()
    db = await _ensure_ready(client, branch_id)
    params = {}
    bm25_cond = _bm25_condition("Chunk", "text", req.query, "q", params)
    where = _filters(req, params)
    cond = bm25_cond + (f" AND {where}" if where else "")
    sql = f"SELECT {_PAYLOAD}, $score AS score, @rid FROM Chunk WHERE {cond} LIMIT {req.top_k}"  # nosec B608 -- cond from _bm25_condition()/_filters() (fixed fragments + params), req.top_k a typed Pydantic int
    src_params = {}
    src_bm25_cond = _bm25_condition("Source", "summary", req.query, "q", src_params)
    src_where = _source_filters(req, src_params)
    src_cond = src_bm25_cond + (f" AND {src_where}" if src_where else "")
    src_sql = f"SELECT {_SOURCE_PAYLOAD}, $score AS score, @rid FROM Source WHERE {src_cond} LIMIT {req.top_k}"  # nosec B608 -- same guarantee as sql above
    tq = time.perf_counter()
    rows = await client.query(db, sql, params=params) if _include_chunk(req) else []
    src_rows = await client.query(db, src_sql, params=src_params) if _include_source(req) else []
    bm25_sec = time.perf_counter() - tq
    merged = sorted(_results(rows + src_rows, rank_score=True), key=lambda r: r.score, reverse=True)
    return SearchResponse(results=merged[:req.top_k],
                          timing={"total_sec": round(time.perf_counter() - t0, 6),
                                  "bm25_sec": round(bm25_sec, 6)})


# -------------------------------------------------------------------- PA-7 graph
_META = {"@rid", "@type", "@cat", "@props", "@in", "@out"}


def _clean(row: dict) -> dict:
    """Drop ArcadeDB record metadata keys from a projected row."""
    return {k: v for k, v in row.items() if k not in _META}


# A read-only SQL guard for the raw /graph/query power-user endpoint. We only
# allow a single SELECT and reject anything that can mutate schema or data.
_SELECT_ONLY = re.compile(r"^\s*select\b", re.IGNORECASE)
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|create|drop|alter|truncate|import|"
    r"grant|revoke|rebuild|move|traverse\s+into)\b", re.IGNORECASE)


def is_read_only_select(sql: str) -> bool:
    """True iff sql is a single read-only SELECT (no DDL/DML, no statement chaining)."""
    s = (sql or "").strip().rstrip(";")
    if ";" in s:                       # no statement chaining
        return False
    return bool(_SELECT_ONLY.match(s)) and not _FORBIDDEN.search(s)


async def _resolve_entity_id(client: ArcadeDBClient, db: str, name: str) -> str | None:
    """Resolve an exact Entity.name to its entity_id -- NOT via `WHERE name =
    :n`. Confirmed live: since Batch 2 put a FULL_TEXT/CJKAnalyzer index on
    Entity(name) (schema_init.py) to power fulltext search, ArcadeDB routes a
    direct equality comparison against that same property through the same
    index instead of an exact lookup -- querying name="金門豬肉" also matched
    an unrelated entity named "金門" purely because they share a bigram, and
    graph_search()'s shortestPath() call on the resulting 2-vertex "single"
    seed then hard-errored ("Only one sourceVertex is allowed"). Entity.entity_id
    keeps its own plain (non-fulltext) unique index and isn't affected --
    confirmed the same bug does NOT reproduce for `entity_id = :n`, or for
    `outV().name = :n` / `inV().name = :n` on RELATION (a computed expression,
    not a direct property lookup on the indexed type). This narrows candidates
    via the same over-inclusive bigram SEARCH_INDEX match Batch 2 already
    uses, then does the real exact comparison in Python."""
    rows = await client.query(
        db, "SELECT entity_id, name FROM Entity WHERE SEARCH_INDEX('Entity[name]', :n) = true",
        params={"n": name})
    for r in rows:
        if r.get("name") == name:
            return r.get("entity_id")
    return None


async def graph_search(client: ArcadeDBClient, branch_id: str,
                       req: GraphSearchRequest) -> GraphSearchResponse:
    """Entity-graph neighbourhood: entities reachable within max_depth RELATION
    hops of the seed, the RELATION edges among them, and the shortest path from
    the seed to each. `req.query`, if given, is a raw SELECT override."""
    db = await _ensure_ready(client, branch_id)

    if req.query:                       # power-user override
        if not is_read_only_select(req.query):
            raise ValueError("query override must be a read-only SELECT")
        rows = [_clean(r) for r in await client.query(db, req.query)]
        return GraphSearchResponse(entities=rows, edges=[], paths=[])

    depth = max(1, min(int(req.max_depth), 5))   # MAXDEPTH needs an int literal
    seed_id = await _resolve_entity_id(client, db, req.entity_name)
    if seed_id is None:
        return GraphSearchResponse(entities=[], edges=[], paths=[])

    entity_sql = (
        f"SELECT name, entity_id, type, mention_count FROM ("
        f"TRAVERSE both('RELATION') FROM (SELECT FROM Entity WHERE entity_id = :id) "
        f"MAXDEPTH {depth}) WHERE @this INSTANCEOF 'Entity'")  # nosec B608 -- depth is int()-coerced and clamped (max(1, min(..., 5))) right above
    seen, entities = set(), []
    for r in await client.query(db, entity_sql, params={"id": seed_id}):
        eid = r.get("entity_id")
        if eid not in seen:
            seen.add(eid)
            entities.append(_clean(r))

    names = [e["name"] for e in entities]
    edges: list[GraphEdge] = []
    paths: list[list[str]] = []
    if names:
        edge_rows = await client.query(
            db, "SELECT relation, outV().name AS from_name, outV().entity_id AS from_id, "
                "inV().name AS to_name, inV().entity_id AS to_id, confidence "
                "FROM RELATION WHERE outV().name IN :ns AND inV().name IN :ns",
            params={"ns": names})
        # Dedup by (from_id, relation, to_id) -- index_relationship() no longer
        # collapses two independent sources asserting the same fact onto one
        # edge (each now gets its own, tagged with its own source_version_id,
        # so delete_by_version() on one doesn't remove a fact another source
        # still supports -- see that function's docstring). That means the
        # same logical relationship can now genuinely be N edges here, same
        # (from,relation,to) with possibly different confidence; last write
        # wins on which one's confidence survives into the response, matching
        # tkg_search()/graphrag_search()'s own all_edges dict-merge pattern
        # for get_subgraph()'s edges (unaffected by this change -- it already
        # merged on the same key before this fix existed to need it).
        deduped: dict[tuple, GraphEdge] = {}
        for e in edge_rows:
            edge = GraphEdge(**_clean(e))
            deduped[(edge.from_id, edge.relation, edge.to_id)] = edge
        edges = list(deduped.values())

        for target in entities:
            target_id = target["entity_id"]
            if target_id == seed_id:
                continue
            prows = await client.query(
                db, "SELECT shortestPath((SELECT FROM Entity WHERE entity_id = :a), "
                    "(SELECT FROM Entity WHERE entity_id = :b), 'BOTH', 'RELATION').name AS path "
                    "FROM (SELECT 1)",
                params={"a": seed_id, "b": target_id})
            path = (prows[0].get("path") if prows else None) or []
            if path:
                paths.append(path)
    return GraphSearchResponse(entities=entities, edges=edges, paths=paths)


def _entity_for_response(e: dict) -> dict:
    """Adds Module 20's matched_entities field names (`id`, `node_kind`) on
    top of Module 25's own (`entity_id`, `mention_count`) -- additive, not a
    rename, so every internal caller still reading e["entity_id"] (subgraph
    expansion, TemporalFact filtering) is unaffected. Found missing by
    comparing live responses from both endpoints against the same real data,
    not from the Pydantic schemas alone (matched_entities is List[Dict[str,
    Any]] on both sides, so the schemas never caught this)."""
    return {**e, "id": e.get("entity_id"), "node_kind": "entity"}


def _moment_for_response(m: dict) -> dict:
    """Same reasoning as _entity_for_response, for matched_moments/moment_ids
    (`id`, `node_kind`, `lvlm_description` on top of `chunk_id`/`lvlm_desc`).
    lvlm_desc is absent on whole-asset summary-embedding moments (no ASR/LVLM
    per-segment fields), so the alias is only added when the source key
    actually exists."""
    out = {**m, "id": m.get("chunk_id"), "node_kind": "moment"}
    if "lvlm_desc" in m:
        out["lvlm_description"] = m["lvlm_desc"]
    return out


# A date-window check on one fact endpoint. Normalised rows (TMP-3: *_state set) are
# compared as UTC ms ranges; rows the backfill hasn't reached yet (*_state NULL) keep the
# string comparison against the window's calendar date, so they behave no worse than
# before until migrated. An unknown endpoint -- NULL before TMP-3, 'unknown' after --
# imposes no constraint on its own side.
# A lower bound on a ms column is written "> :x_after" (bound - 1), never ">=": on
# ArcadeDB 26.10 an index range scan with an inclusive lower bound drops rows that share
# a key (schema_init.py, TMP-4). Equivalent for integer ms.
_ENDPOINT_CHECK = ("(({p}_state = 'known' AND {col} {ms_op} :{ms}) OR {p}_state = 'unknown' "
                   "OR ({p}_state IS NULL AND (time_{side} IS NULL OR time_{side} {op} :{d})))")


def _endpoint_check(side: str, col: str, op: str, ms: str, d: str) -> str:
    ms_op = ">" if op == ">=" else op
    return _ENDPOINT_CHECK.format(p=side[0], side=side, col=col, op=op, ms_op=ms_op, ms=ms, d=d)


def _temporal_fact_window(time_start: str | None, time_end: str | None,
                          tz: str | None = None) -> tuple[list[str], dict]:
    """WHERE fragments + params that restrict TemporalFact rows to a window.

    `time_start` is a lower bound on fact.time_start and `time_end` an upper bound
    on fact.time_end (the window is containment, not overlap), and a NULL endpoint
    imposes no constraint on *that* side.

    A NULL endpoint must not, however, let a fact escape the *other* bound of the
    window: an open-ended fact (no time_end) that starts after the window's end, or
    a fact with no time_start that ended before the window's start, lies entirely
    outside the window. That is what the two `... <= :te` / `... >= :ts` clauses on
    the opposite endpoint are for. For a fact with both endpoints they are implied
    by the other two clauses (time_start <= time_end), so only facts with a NULL
    endpoint are affected; a fact with both endpoints NULL still passes.

    TMP-3: the window bounds are parsed first, whatever form the caller sent
    ("2011", "2011-01-01", "2011-01-01T00:00:00", with or without a zone): the lower
    bound is the start of time_start's range, the upper bound the end of time_end's
    range, so "2011".."2011" is the whole year. A normalised fact's start range must
    begin at or after the lower bound and its end range finish by the upper bound.
    An unparseable bound raises DateParseError (a ValueError -> 400): a query must
    never silently lose its time requirement.
    """
    tz = tz or settings.temporal_default_timezone
    lo, hi = parse_bound(time_start, tz), parse_bound(time_end, tz)
    clauses: list[str] = []
    params: dict = {}
    if lo is not None:
        clauses.append(_endpoint_check("start", "s_lo", ">=", "ts_after_ms", "ts"))
        clauses.append(_endpoint_check("end", "e_hi", ">=", "ts_after_ms", "ts"))
        params["ts_after_ms"], params["ts"] = lo.lo_ms - 1, lo.lo_date
    if hi is not None:
        clauses.append(_endpoint_check("end", "e_hi", "<=", "te_ms", "te"))
        clauses.append(_endpoint_check("start", "s_lo", "<=", "te_ms", "te"))
        params["te_ms"], params["te"] = hi.hi_ms, hi.hi_date
    return clauses, params


def _intersection_window(time_start: str | None, time_end: str | None,
                         tz: str | None = None) -> tuple[list[str], dict]:
    """P07: WHERE fragments for inclusive intersection with the window -- the fact can start
    by the window's end and end by its start. A necessary condition for every Allen relation
    but before/after, so it only narrows the read; temporal_match decides. Like
    _temporal_fact_window, an endpoint that isn't known imposes nothing on its side, and a
    row not normalised yet passes (its legacy strings are parsed when it is classified)."""
    tz = tz or settings.temporal_default_timezone
    lo, hi = parse_bound(time_start, tz), parse_bound(time_end, tz)
    clauses: list[str] = []
    params: dict = {}
    if hi is not None:
        clauses.append("(s_state IS NULL OR s_state <> 'known' OR s_lo <= :te_ms)")
        params["te_ms"] = hi.hi_ms
    if lo is not None:
        # "> bound - 1", never ">=": see _ENDPOINT_CHECK
        clauses.append("(e_state IS NULL OR e_state <> 'known' OR e_hi > :ts_after_ms)")
        params["ts_after_ms"] = lo.lo_ms - 1
    return clauses, params


# read to classify the fact (temporal_match) and to describe its dates (_with_dates); not returned
_DATE_COLUMNS = (*temporal_match.STATE_COLUMNS, "confirmed_active_hi", "timezone")
_FACT_COLUMNS = ("fact_id, entity, entity_id, relation, value, time_start, time_end, "
                 "confidence, source_version_id, precision, "
                 # P09: a fact's evidence travels with it (P11/P12/P13 write these; older rows have none)
                 "date_text, source_sentence, extent, anchor, "
                 # P15: a fact inferred by reasoning, and the facts it rests on
                 "derived, support_ids, " + ", ".join(_DATE_COLUMNS))


def _endpoint_range(fact: dict, p: str, side: str, tz: str) -> tuple[int, int] | None:
    if fact.get(f"{p}_state") == "known":
        lo, hi = fact.get(f"{p}_lo"), fact.get(f"{p}_hi")
        return (lo, hi) if lo is not None and hi is not None else None
    if fact.get(f"{p}_state") is not None:
        return None
    try:                                     # not normalised yet: its legacy string, as the backfill reads it
        b = parse_bound(fact.get(f"time_{side}"), tz)
    except DateParseError:
        return None
    return (b.lo_ms, b.hi_ms) if b else None


# v2 (P09, §5.9): read with every v2 fact to build its `interval` and `provenance`; not returned as such
_V2_COLUMNS = (", timeline_id, media_start_ms, media_end_ms, "
               "out('OBSERVED_IN').chunk_id AS _chunks, out('OBSERVED_IN').page_numbers AS _pages")
_V2_ONLY = ("timeline_id", "media_start_ms", "media_end_ms", "_chunks", "_pages")


def _iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _interval(fact: dict, tz: str) -> dict:
    """§5.9: the fact's interval as stored -- each endpoint's state and range (UTC), the end's confirmation
    when it is ongoing. A row not normalised yet is read from its strings, as the classifier reads it."""
    def side(p: str, name: str) -> dict:
        if fact.get(f"{p}_state") == "ongoing":
            return {"state": "ongoing", "confirmed_active_at": _iso(fact.get("confirmed_active_at"))}
        rng = _endpoint_range(fact, p, name, tz)
        return {"state": "known", "lo": _iso(rng[0]), "hi": _iso(rng[1])} if rng else {"state": "unknown"}
    return {"timeline_id": fact.get("timeline_id") or WORLD_TIMELINE, "extent": fact.get("extent"),
            "precision": fact.get("precision"), "start": side("s", "start"), "end": side("e", "end")}


def _first(value):
    """The first item, through nesting: a traversal returns a list per chunk, and a chunk's pages are a list."""
    while isinstance(value, list):
        value = value[0] if value else None
    return value


def _provenance(fact: dict) -> dict:
    """§5.9: where the fact was read -- its source, the chunk that states it and that chunk's pages, where in
    a recording it was said, and how its date was anchored."""
    start, end = fact.get("media_start_ms"), fact.get("media_end_ms")
    return {"source_version_id": fact.get("source_version_id"), "chunk_id": _first(fact.get("_chunks")),
            "page": _first(fact.get("_pages")) or None,
            "media_ms": [start, end] if start is not None or end is not None else None,
            "anchor": fact.get("anchor")}


def _with_dates(fact: dict) -> dict:
    """D8: `when` -- the fact's dates at the precision it has ("2024-07", "2008 to 2013"),
    for whatever writes an answer from it. time_start / time_end pad a month or a year to a
    day, so a model reading only them states a day the source never gave. `precision` as
    stored. The columns used to build it, and to classify the fact, are dropped from the
    response -- so this runs once per fact, while they are still there (tkg_search's judged)."""
    tz = fact.get("timezone") or settings.temporal_default_timezone
    if fact.get("derived") and fact.get("date_text"):
        when = fact["date_text"]                  # P15: its sound bounds, labelled "(derived)" -- never a stated date
    else:
        when = describe_dates(_endpoint_range(fact, "s", "start", tz), _endpoint_range(fact, "e", "end", tz), tz,
                              ongoing=fact.get("e_state") == "ongoing")
    return {**{k: v for k, v in fact.items() if k not in _DATE_COLUMNS}, "when": when}


class _Scan:
    """P08 (v2): one page's bounded read of the candidates, in time-key order (contract.time_key).

    Each read takes the facts after `after`, ordered by key, at most `budget` of them. A read that had
    more stops there, and `cut` is the smallest key a read stopped at: every candidate up to `cut` has
    been read by every read, and nothing after it is used. Rows not normalised yet (written before
    TMP-3) can't be ordered in SQL; they are read whole and kept by key the same way."""

    def __init__(self, after: list | None, budget: int, tz: str):
        self.after, self.budget, self.tz = after, max(1, budget), tz
        self.cut: list | None = None

    def key(self, row: dict) -> list:
        domain = temporal_match.fact_domain(row, self.tz)
        return contract.time_key({contract.START_KEY: domain.start.lo_ms if domain else None,
                                  "fact_id": row.get("fact_id")})

    def dated(self) -> tuple[list[str], dict] | None:
        """Keyset clauses for rows with a known start; None when the read starts after all of them."""
        if self.after is None:
            return [], {}
        if self.after[0]:
            return None
        return (["(s_lo > :scan_ms OR (s_lo = :scan_ms AND fact_id > :scan_id))"],
                {"scan_ms": self.after[1], "scan_id": self.after[2]})

    def undated(self) -> tuple[list[str], dict]:
        if self.after is None or not self.after[0]:
            return [], {}
        return ["fact_id > :scan_id"], {"scan_id": self.after[2]}

    def order(self, dated: bool) -> str:
        return (" ORDER BY s_lo, fact_id" if dated else " ORDER BY fact_id") + f" LIMIT {self.budget + 1}"

    def took(self, rows: list[dict]) -> list[dict]:
        """A read's rows, at most the budget; notes where a read that had more stopped."""
        if len(rows) <= self.budget:
            return rows
        rows = rows[:self.budget]
        last = self.key(rows[-1])
        self.cut = last if self.cut is None or last < self.cut else self.cut
        return rows

    def only(self, rows: list[dict]) -> list[dict]:
        """The rows inside this read's slice: after `after`, up to `cut`."""
        out = []
        for r in rows:
            k = self.key(r)
            if (self.after is None or k > self.after) and (self.cut is None or k <= self.cut):
                out.append(r)
        return out


_ALL = 100_000_000          # an explicit LIMIT: without one, ArcadeDB's HTTP API returns 20 000 rows at most


async def _scan_read(client: ArcadeDBClient, db: str, columns: str, where: list[str], params: dict,
                     scan: _Scan | None, start: str) -> list[dict]:
    """One SELECT; with a scan (v2), bounded and ordered for the rows' start state (`known` | `unknown` |
    `legacy`, the last read whole)."""
    order = ""
    if scan is not None:
        columns += _V2_COLUMNS
    if scan is not None and start != "legacy":
        keyset = scan.dated() if start == "known" else scan.undated()
        if keyset is None:
            return []
        where, params = [*where, *keyset[0]], {**params, **keyset[1]}
        order = scan.order(start == "known")
    sql = f"SELECT {columns} FROM TemporalFact WHERE {' AND '.join(where)}{order or f' LIMIT {_ALL}'}"  # nosec B608 -- fixed fragments only; every value is a bound parameter, LIMIT an int
    rows = [_clean(r) for r in await client.query(db, sql, params=params)]
    return scan.took(rows) if scan is not None and start != "legacy" else rows


async def _entity_rows(client: ArcadeDBClient, db: str, entity_ids: list[str], window_clauses: list[str],
                       window_params: dict, scan: _Scan | None) -> list[dict]:
    """The matched entities' active facts in the window. v1: one read in time_start order; v2: bounded
    reads by start state (_Scan)."""
    # status IS NULL treated as active, not excluded -- TemporalFact.status
    # is a new property (see schema_init.py); existing per-user databases
    # created before it existed have no way to backfill it, so NULL means
    # "predates the migration", not "archived".
    where = ["entity_id IN :eids", "(status IS NULL OR status = 'active')", *window_clauses]
    params = {"eids": entity_ids, **window_params}
    if scan is None:
        sql = (f"SELECT {_FACT_COLUMNS} FROM TemporalFact WHERE {' AND '.join(where)} "  # nosec B608 -- _FACT_COLUMNS is a fixed constant, clauses built above from hardcoded literals + *window_clauses (same pattern)
               f"ORDER BY time_start ASC LIMIT {_ALL}")
        return [_clean(r) for r in await client.query(db, sql, params=params)]
    rows: dict[str, dict] = {}
    for state, start in (("s_state = 'known'", "known"), ("s_state = 'unknown'", "unknown"),
                         ("s_state IS NULL", "legacy")):
        for r in await _scan_read(client, db, _FACT_COLUMNS, [*where, state], params, scan, start):
            rows.setdefault(r.get("fact_id") or r.get("@rid"), r)
    return list(rows.values())


async def _window_candidates(client: ArcadeDBClient, db: str, window_clauses: list[str],
                             window_params: dict, with_evidence: bool, intersect: bool = False,
                             scan: _Scan | None = None) -> list[dict]:
    """TMP-4 (D13): every active fact in the tenant inside the window -- no entity gate.

    Three disjoint reads, each with the plain predicate its rows need -- the combined
    legacy/normalised window predicate costs ~0.5 ms a row to evaluate, so a scan must
    not apply it to the whole tenant:
      - start known, on the world timeline: served by the (timeline_id, s_lo) index,
        with the window as integer comparisons;
      - start unknown (TMP-1: never constrains its own side): the s_state index;
      - not on a timeline yet (written before TMP-3/TMP-4, until the backfill reaches
        them): the full window predicate, run only when such a row exists.
    The window semantics are the same as _temporal_fact_window's -- or, with `intersect`,
    _intersection_window's (P07), whose clauses are the third read's."""
    columns = _FACT_COLUMNS + (", out('OBSERVED_IN').text AS evidence" if with_evidence else "")
    active = "(status IS NULL OR status = 'active')"
    params = {**window_params, "tl": WORLD_TIMELINE}
    lower, upper = "ts_after_ms" in window_params, "te_ms" in window_params
    if intersect:
        end_checks = ["(e_state <> 'known' OR e_hi > :ts_after_ms)"] if lower else []
        start_checks = ["s_lo <= :te_ms"] if upper else []
    else:
        end_checks = ([("(e_state = 'unknown' OR e_hi > :ts_after_ms)")] if lower else []) + \
                     ([("(e_state = 'unknown' OR e_hi <= :te_ms)")] if upper else [])
        start_checks = ([("s_lo > :ts_after_ms")] if lower else []) + \
                       ([("s_lo <= :te_ms")] if upper else [])  # never ">=": see _ENDPOINT_CHECK
    known_start = ["timeline_id = :tl", "s_state = 'known'", *start_checks, *end_checks, active]
    unknown_start = ["s_state = 'unknown'", "timeline_id = :tl", *end_checks, active]
    reads = [(known_start, "known"), (unknown_start, "unknown")]
    if await client.query(db, "SELECT fact_id FROM TemporalFact WHERE timeline_id IS NULL LIMIT 1"):
        reads.append((["timeline_id IS NULL", active, *window_clauses], "legacy"))
    rows: dict[str, dict] = {}
    for scope, start in reads:
        for r in await _scan_read(client, db, columns, scope, params, scan, start):
            rows.setdefault(r.get("fact_id") or r.get("@rid"), r)
    return list(rows.values())


def _keyword_forms(keyword: str) -> tuple[str, ...]:
    """The keyword, and its singular when it looks like an English plural ("releases" must
    still find "released", "phones" find "phone")."""
    k = keyword.casefold()
    if len(k) > 3 and k.endswith("s") and not k.endswith("ss"):
        return (k, k[:-1])
    return (k,)


def _mentions_all(fact: dict, keywords: list[str]) -> bool:
    """Every keyword (case-insensitive) appears in the fact or the passage it was read from."""
    evidence = fact.get("evidence") or []
    if isinstance(evidence, str):
        evidence = [evidence]
    text = " ".join(str(v) for v in [fact.get("entity"), fact.get("relation"), fact.get("value"), *evidence]
                    if v).casefold()
    return all(any(form in text for form in _keyword_forms(k)) for k in keywords)


def _by_time_start(fact: dict) -> tuple:
    return (fact.get("time_start") is None, fact.get("time_start") or "", fact.get("fact_id") or "")


_STATED_NOTE = re.compile(r"\s*\((?:no (?:start|end) date stated|derived|ongoing)\)\s*$", re.IGNORECASE)


def claimed_range(text: str, tz: str) -> tuple[int, int] | None:
    """A claimed date as (lo_ms, hi_ms), or None when unreadable. Besides what the date grammar reads, it
    takes a date written the way TKG writes one (D8 `when`, which an answer copies): "2013-07..2013-09"
    (some time in that range) and a trailing "(no end date stated)" or "(ongoing)" note."""
    text = _STATED_NOTE.sub("", text or "").strip()
    parts = text.split("..")
    try:
        bounds = [parse_bound(p.strip(), tz) for p in parts] if len(parts) == 2 else [parse_bound(text, tz)]
    except DateParseError:
        return None
    if not all(bounds):
        return None
    return bounds[0].lo_ms, bounds[-1].hi_ms


async def verify_claims(client: ArcadeDBClient, branch_id: str, claims: list[dict], evidence: list[str],
                        complete: bool, tz: str | None = None) -> dict:
    """P17: check an answer's temporal claims against the tenant's active facts (app.temporal.claims).
    Returns the verdicts and, for rendering, each cited fact as TKG gives it (with `when`)."""
    db = await _ensure_ready(client, branch_id)
    tz = tz or settings.temporal_default_timezone
    ids = sorted({f for c in claims if isinstance(c, dict) for f in claims_mod.cited(c) if isinstance(f, str)}
                 & set(evidence))
    rows = await client.query(
        db, f"SELECT {_FACT_COLUMNS} FROM TemporalFact WHERE fact_id IN :ids "  # nosec B608 -- fixed fragments, bound values
            "AND (status IS NULL OR status = 'active')", params={"ids": ids}) if ids else []
    facts = {}
    for r in rows:
        r = _clean(r)
        zone = r.get("timezone") or settings.temporal_default_timezone
        facts[r["fact_id"]] = ({**r, "when": _with_dates(r)["when"], "confirmed_active_at": _iso(r.get("confirmed_active_at")),
                                "confirmed_active_when": describe_confirmation(r.get("confirmed_active_at"),
                                                                               r.get("confirmed_active_hi"), zone)},
                               temporal_match.fact_domain(r, tz))

    verdicts = claims_mod.verify(claims, set(evidence), facts, complete, lambda text: claimed_range(text, tz))
    shown = {fid: {k: row.get(k) for k in ("fact_id", "entity", "relation", "value", "when", "source_version_id")}
             for fid, (row, _) in facts.items()}
    return {"verdicts": verdicts, "all_verified": all(v["verified"] for v in verdicts), "facts": shown}


# The facts the index counts can't tell apart (reference.fact_keys): written before the keys, retired, not on
# the world timeline, or without a known / unknown start. Few, and each read alone: ArcadeDB runs each of these
# as one cheap scan, but reads every fact through an index for an OR of them, or for an equality on timeline_id
# or s_state.
_SPECIAL = ("ref_terms IS NULL", "status <> 'active'", "timeline_id <> 'world'",
            "ifnull(s_state, '') NOT IN ['known', 'unknown']")


def _reference_candidate(row: dict) -> bool:
    """A fact _window_candidates reads (unwindowed): active, and on the world timeline with a known or
    unknown start, or written before the timeline existed."""
    return (row.get("status") in (None, "active")
            and (row.get("timeline_id") is None
                 or (row.get("timeline_id") == WORLD_TIMELINE and row.get("s_state") in ("known", "unknown"))))


async def _reference_candidates(client: ArcadeDBClient, db: str, text: str, scope: frozenset[str] | None,
                                ) -> tuple[list[dict], tuple[dict[str, int], int] | None]:
    """The facts a reference text can resolve to, and the counts its words are weighted by
    (reference.to_read). The facts and each word's facts are counted through indexes; only the facts having
    one of the rarest words are read. The few facts the index can't tell apart (_SPECIAL) are read and
    settled here: a retired fact is taken out of the counts, and a fact with no keys yet is keyed from its text."""
    terms = contract.query_terms(text)
    if not terms or scope == frozenset():
        return [], None
    in_scope = "source_version_id IN :scope"
    params: dict = {"scope": sorted(scope)} if scope is not None else {}

    special: dict[str, dict] = {}
    for clause in _SPECIAL:
        rows = await client.query(db, f"SELECT {_FACT_COLUMNS}, status, timeline_id, ref_terms FROM TemporalFact "  # nosec B608 -- fixed fragments, bound values
                                      f"WHERE {clause}{f' AND {in_scope}' if scope is not None else ''} LIMIT {_ALL}",
                                  params=params)
        for r in rows:
            special.setdefault(r.get("fact_id"), r)
    excluded = {fid for fid, r in special.items() if not _reference_candidate(r)}
    unkeyed = {fid: reference.fact_keys(r) for fid, r in special.items()
               if fid not in excluded and r.get("ref_terms") is None}
    keyed_out = [set(r.get("ref_terms") or ()) for fid, r in special.items() if fid in excluded]

    async def count(clause: str, p: dict) -> int:
        rows = await client.query(db, f"SELECT count(*) AS n FROM TemporalFact{clause}", params=p)  # nosec B608 -- fixed fragments, bound values
        return int(rows[0].get("n") or 0) if rows else 0

    n = await count(f" WHERE {in_scope}" if scope is not None else "", params) - len(excluded)
    having = {}
    for t in terms:
        k = reference.term_key(t)
        indexed = await count(f" WHERE ref_terms CONTAINS :k{f' AND {in_scope}' if scope is not None else ''}",
                              {**params, "k": k})
        having[t] = indexed - sum(k in keys for keys in keyed_out) + sum(k in keys for keys in unkeyed.values())

    found: dict[str, dict] = {}
    for t in reference.to_read(terms, having):
        if not having[t]:
            continue
        k = reference.term_key(t)
        rows = await client.query(db, f"SELECT {_FACT_COLUMNS} FROM TemporalFact WHERE ref_terms CONTAINS :k"  # nosec B608 -- fixed fragments, bound values
                                      f"{f' AND {in_scope}' if scope is not None else ''} LIMIT {_ALL}",
                                  params={**params, "k": k})
        for r in rows:
            if r.get("fact_id") not in excluded:
                found.setdefault(r.get("fact_id"), _clean(r))
        for fid, keys in unkeyed.items():
            if k in keys:
                found.setdefault(fid, _clean({c: v for c, v in special[fid].items() if c not in ("status", "timeline_id", "ref_terms")}))
    return list(found.values()), (having, n)


async def _resolve_reference(client: ArcadeDBClient, db: str, req: TKGRequest, tz: str,
                             scope: frozenset[str] | None = None) -> tuple[reference.Resolution, dict]:
    """P16: the event `reference` names, among the tenant's active facts (app.temporal.reference) --
    with a `source_filter` (P21), among those sources' facts only."""
    active = "(status IS NULL OR status = 'active')"
    if "fact_id" in req.reference:
        rows = await client.query(
            db, f"SELECT {_FACT_COLUMNS} FROM TemporalFact WHERE fact_id = :f AND {active}",  # nosec B608 -- fixed fragments, bound value
            params={"f": req.reference["fact_id"]})
        row = _clean(rows[0]) if rows else None
        if row is not None and scope is not None and row.get("source_version_id") not in scope:
            row = None
        res = reference.by_fact_id(row, temporal_match.fact_domain(row, tz) if row else None)
    else:
        rows, counts = await _reference_candidates(client, db, req.reference["text"], scope)
        res = reference.by_text(req.reference["text"], [(r, temporal_match.fact_domain(r, tz)) for r in rows], counts)
    fact_out = _with_dates(res.fact) if res.fact else None
    return res, reference.describe(res, {**req.reference, "relations": req.reference_relations}, fact_out)


async def tkg_search(client: ArcadeDBClient, branch_id: str, req: TKGRequest) -> TKGResponse:
    """TKG (Batch 5 of the graph/TKG parity plan): natural-language query ->
    entity fulltext search -> subgraph expansion -> time-windowed TemporalFacts.
    Ported from Module 20's tkg_query() handler (main.py:383), reusing
    graph_query.py's Batch 2/3 primitives.

    TMP-4 (D13): a question that names no entity is no longer answered with nothing --
      - an entity is named -- `entity`, else the query text fulltext-matches one:
                           facts of the matched entities, plus facts in the window whose
                           evidence mentions the name -- `keywords` when given, else
                           `entity` (`entity` given but matching nothing: no facts, never
                           widened)
      - else `keywords`:   facts in the window whose evidence mentions every keyword
      - else:              every fact in the window (temporal-only retrieval)
    A fact about something else can still be about the named one: "Google announced a
    special version of the Samsung Galaxy S4" belongs to Google, but answers "Samsung
    2010-2016". Facts found that way, and the last two kinds, return at most `limit`
    facts after filtering; `complete` says whether that was all of them. The subgraph /
    moments context comes from the same entity match.

    P07 (§5.9): with a window, every fact carries its Allen relations to it. `match` /
    `relations` then select facts by those relations instead of containment: the SQL read
    is only a necessary prefilter (inclusive intersection, or none when before/after are
    accepted), and allen.py decides -- before `limit` is applied.

    P16 (v2): with a `reference`, the event is resolved first (app.temporal.reference). Unless
    it resolves to one dated event, no facts are returned and `reference` says why (ambiguous,
    with the candidates; not_found; undated). Otherwise every retrieved fact -- other than the
    event's own rows -- is related to it, and kept by `reference_relations` and `certainty`
    (allen.reference); a window, when given, still applies too.

    Same node/edge accumulation as graphrag_search(), plus Module 20's own
    fallback: if the matched entities' subgraphs found no moments at all, fall
    back to searching moments directly by the query text."""
    v2 = req.version == 2
    if v2:
        contract.check_v2(req)                         # ContractError -> 400, before any work
        req = req.model_copy(update=dict(zip(("time_start", "time_end"), contract.window_of(req), strict=True)))
    db = await _ensure_ready(client, branch_id)
    # parsed before any query runs: a bad bound is a 400 even when no entity matches
    tz = (req.timezone if v2 and req.timezone else None) or settings.temporal_default_timezone
    # v2: the view the question is asked in, returned with the answer -- never evidence (§5.1)
    asked_at = (contract.as_of_ms(req, tz) or int(time.time() * 1000)) if v2 else None
    w0, w1 = temporal_match.window_ms(req.time_start, req.time_end, tz)
    windowed = w0 is not None or w1 is not None
    # v1 without match/relations keeps its containment read; v2 always selects by Allen relation,
    # `inside` by default (§5.9), so `certainty` applies to every windowed v2 request
    by_allen = windowed and (v2 or bool(req.match or req.relations))
    accepted = temporal_match.relation_set(req.match, req.relations)
    intersect = by_allen and temporal_match.needs_intersection(accepted)
    if not by_allen:
        window_clauses, window_params = _temporal_fact_window(req.time_start, req.time_end, tz)
    elif intersect:
        window_clauses, window_params = _intersection_window(req.time_start, req.time_end, tz)
    else:
        window_clauses, window_params = [], {}      # before/after accepted: no safe prefilter, read all

    scope = frozenset(req.source_filter) if v2 and req.source_filter else None    # P21
    ref, ref_block = (await _resolve_reference(client, db, req, tz, scope)) if v2 and req.reference else (None, None)
    ref_accepted = frozenset(req.reference_relations or ())
    invalid: dict[str, str] = {}                       # v2: fact_id -> why it could not be classified (§5.4)

    def judged(facts: list[dict]) -> list[dict]:
        """Classify against the window; with `match`/`relations` (always in v2), keep only accepted facts.
        With a reference, also against the event (P16) -- and nothing at all when it did not resolve."""
        if ref is not None and ref.status != "resolved":
            return []
        out = []
        for f in facts:
            if scope is not None and f.get("source_version_id") not in scope:
                continue                               # P21: outside the requested sources
            domain = temporal_match.fact_domain(f, tz) if v2 or ref is not None else None
            keep, allen = temporal_match.judge(f, w0, w1, accepted, req.certainty, tz) if windowed else (True, None)
            if v2 and windowed and allen is None:
                invalid[f.get("fact_id")] = temporal_match.invalid_reason(domain)
            if not keep and by_allen:
                continue
            if ref is not None:
                if f.get("fact_id") in ref.same_event:
                    continue                           # the event itself is not relative to itself
                ref_keep, vs_ref = reference.relate(domain, ref.domain, ref_accepted, req.certainty)
                if v2 and vs_ref is None:
                    invalid[f.get("fact_id")] = temporal_match.invalid_reason(domain)
                if not ref_keep:
                    continue
                allen = {**(allen or {}), "reference": vs_ref}
            fact = {**_with_dates(f), **({"allen": allen} if windowed or ref is not None else {})}
            if v2:
                fact = {**{k: v for k, v in fact.items() if k not in _V2_ONLY},
                        "interval": _interval(f, tz), "provenance": _provenance(f),
                        # v2 orders by the start in ms, not by the day-padded time_start string
                        contract.START_KEY: domain.start.lo_ms if domain else None}
            out.append(fact)
        return out
    entity = (req.entity or "").strip() or None
    keywords = [k.strip() for k in (req.keywords or []) if k and k.strip()]

    entities = await graph_query.fulltext_search_entities(
        client, branch_id, entity or req.query, limit=req.limit, score_threshold=req.score_threshold)

    all_nodes: dict[str, dict] = {}
    all_edges: dict[tuple, dict] = {}
    all_moments: dict[str, dict] = {}

    if entities:
        sg_results = await asyncio.gather(
            *[graph_query.get_subgraph(client, branch_id, e["entity_id"], max_depth=req.max_depth, limit=req.limit)
              for e in entities],
            return_exceptions=True)
        for sg in sg_results:
            if isinstance(sg, Exception):
                continue
            for n in sg["nodes"]:
                all_nodes[n["id"]] = n
                if "Chunk" in n["labels"]:
                    all_moments.setdefault(n["id"], {"moment_id": n["id"], **n["properties"]})
            for edge in sg["edges"]:
                all_edges[(edge["from_id"], edge["type"], edge["to_id"])] = edge

    if not all_moments:
        try:
            moment_hits = await graph_query.fulltext_search_moments(
                client, branch_id, req.query, limit=req.limit,
                score_threshold=req.score_threshold * 0.6)  # same 0.6 discount Module 20 uses for moments
            for m in moment_hits:
                all_moments.setdefault(m["chunk_id"], {"moment_id": m["chunk_id"], **m})
        except Exception as exc:  # noqa: BLE001 -- ArcadeDB query errors from graph_query; best-effort fallback, fails open to no moments, logged
            logger.warning("[tkg_search] moment fulltext fallback failed: %s", exc)

    temporal_facts: list[dict] = []
    complete = True
    pool: list[dict] = []                              # v2: every match, ranked and paged below
    # v2 (P08): every read bounded by the budget, in time-key order from the cursor's position
    scan = _Scan(contract.scan_after(req), settings.tkg_candidate_budget, tz) if v2 else None
    if entity or entities:
        retrieval = "entity"
        entity_ids = [e["entity_id"] for e in entities]
        if entity_ids:
            own_rows = await _entity_rows(client, db, entity_ids, window_clauses, window_params, scan)
            names = keywords or ([entity] if entity else [])
            read = (await _window_candidates(client, db, window_clauses, window_params, True, intersect, scan)
                    if names else [])
            if scan is not None:                       # the slice every read covered
                own_rows, read = scan.only(own_rows), scan.only(read)
            temporal_facts = judged(own_rows)
            if names:
                # facts of other entities whose evidence mentions the name, same rule as `keywords` alone
                own = {f.get("fact_id") for f in own_rows}
                mentions = judged([f for f in read if f.get("fact_id") not in own and _mentions_all(f, names)])
                complete = len(mentions) <= req.limit
                pool = temporal_facts + mentions
                temporal_facts += [{k: v for k, v in f.items() if k != "evidence"} for f in mentions[:req.limit]]
                temporal_facts.sort(key=_by_time_start)
            else:
                pool = list(temporal_facts)
    else:
        retrieval = "keywords" if keywords else "temporal"
        candidates = await _window_candidates(client, db, window_clauses, window_params, bool(keywords), intersect,
                                              scan)
        if scan is not None:
            candidates = scan.only(candidates)
        if keywords:
            candidates = [f for f in candidates if _mentions_all(f, keywords)]
        candidates = judged(candidates)
        candidates.sort(key=_by_time_start)
        complete = len(candidates) <= req.limit
        pool = candidates
        temporal_facts = [{k: v for k, v in f.items() if k != "evidence"} for f in candidates[:req.limit]]

    next_cursor, total = None, None
    if v2:                                             # P08: the whole result ranked, then one page of it
        shown, next_cursor, total = contract.page(pool, req, scan.cut)
        temporal_facts = [{k: v for k, v in f.items() if k not in ("evidence", contract.START_KEY)} for f in shown]
        complete = next_cursor is None

    return TKGResponse(
        query=req.query, matched_entities=[_entity_for_response(e) for e in entities],
        subgraph_nodes=list(all_nodes.values()), subgraph_edges=list(all_edges.values()),
        temporal_facts=temporal_facts,
        moment_ids=[_moment_for_response(m) for m in all_moments.values()],
        retrieval=retrieval, complete=complete,
        version=2 if v2 else 1, sort=(req.sort or "time") if v2 else None, cursor=next_cursor, total=total,
        reference=ref_block,
        invalid_facts=([{"fact_id": k, "reason": v} for k, v in sorted(invalid.items())]
                       if v2 and (windowed or ref is not None) else None),
        as_of=_iso(asked_at) if v2 else None,
    )


async def graphrag_search(client: ArcadeDBClient, branch_id: str,
                          req: GraphRAGRequest) -> GraphRAGResponse:
    """GraphRAG (Batch 4 of the graph/TKG parity plan): natural-language query
    -> entity + moment fulltext search -> subgraph expansion -> citations.
    Ported from Module 20's query_graph_rag() (neo4j_reader.py), same
    assembly order, onto graph_query.py's ArcadeDB/Cypher primitives:

    1. entity fulltext search (graph_query.fulltext_search_entities)
    2. moment fulltext search (graph_query.fulltext_search_moments), independent
       of (1) -- a query can hit moments with no entity match at all
    3. subgraph expansion per matched entity, in parallel (graph_query.get_subgraph)
       -- collects nodes/edges/moment ids reachable from each matched entity
    4. per-moment subgraph per matched moment, in parallel (graph_query.get_moment_subgraph)
       -- collects the Source + Entities around each fulltext-matched moment
    5. dedupe nodes/edges by id (last write wins, same as Module 20); moments
       found by (2) overwrite any bare entry from (3) so citations carry
       matched_via/snippets wherever fulltext actually found the moment
    6. sort moments by (version_id, start_sec), build [n]-labeled citations

    Unlike Module 20, no separate "enrich moments with filename/upload_time
    from Source nodes" step is needed -- Module 25's Chunk rows already carry
    filename/upload_time directly (Module 20's Moment nodes don't)."""
    await _ensure_ready(client, branch_id)  # fail fast if the caller's DB doesn't exist yet

    entities = await graph_query.fulltext_search_entities(
        client, branch_id, req.query, limit=req.limit, score_threshold=req.score_threshold)
    moments = await graph_query.fulltext_search_moments(
        client, branch_id, req.query, limit=req.limit, strategy=req.strategy,
        score_threshold=req.score_threshold * 0.6)  # same 0.6 discount Module 20 uses for moments

    all_nodes: dict[str, dict] = {}
    all_edges: dict[tuple, dict] = {}
    all_moment_ids: dict[str, dict] = {}

    if entities:
        sg_results = await asyncio.gather(
            *[graph_query.get_subgraph(client, branch_id, e["entity_id"], max_depth=req.max_depth, limit=req.limit)
              for e in entities],
            return_exceptions=True)
        for sg in sg_results:
            if isinstance(sg, Exception):
                continue
            for n in sg["nodes"]:
                all_nodes[n["id"]] = n
                if "Chunk" in n["labels"]:
                    all_moment_ids.setdefault(n["id"], {"moment_id": n["id"], **n["properties"]})
            for edge in sg["edges"]:
                all_edges[(edge["from_id"], edge["type"], edge["to_id"])] = edge

    if moments:
        moment_sg_results = await asyncio.gather(
            *[graph_query.get_moment_subgraph(client, branch_id, m["chunk_id"]) for m in moments],
            return_exceptions=True)
        for moment, sg in zip(moments, moment_sg_results):
            if not isinstance(sg, Exception):
                for n in sg["nodes"]:
                    all_nodes[n["id"]] = n
            # fulltext-matched moment overwrites any bare entry from the
            # subgraph pass above, so matched_via/snippets survive into citations
            all_moment_ids[moment["chunk_id"]] = {"moment_id": moment["chunk_id"], **moment}

    sorted_moments = sorted(
        all_moment_ids.values(), key=lambda m: (m.get("version_id") or "", m.get("start_sec") or 0))
    citations = [
        {
            "label": f"[{i + 1}]",
            "moment_id": m["moment_id"],
            "version_id": m.get("version_id"),
            "start_sec": m.get("start_sec"),
            "end_sec": m.get("end_sec"),
            "matched_via": m.get("matched_via", []),
            "snippets": m.get("snippets", {}),
        }
        for i, m in enumerate(sorted_moments)
    ]

    return GraphRAGResponse(
        query=req.query, strategy=req.strategy,
        matched_entities=[_entity_for_response(e) for e in entities],
        matched_moments=[_moment_for_response(m) for m in moments],
        nodes=list(all_nodes.values()), relationships=list(all_edges.values()),
        moment_ids=[_moment_for_response(m) for m in sorted_moments], citations=citations,
    )


async def list_entities(client: ArcadeDBClient, branch_id: str, *,
                        type: str | None = None, limit: int = 50, offset: int = 0) -> dict:
    """Paginated list of Entity vertices with type and mention_count."""
    db = await _ensure_ready(client, branch_id)
    params: dict = {}
    where = ""
    if type is not None:
        where = " WHERE type = :t"
        params["t"] = type
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    rows = await client.query(
        db, f"SELECT entity_id, name, type, description, mention_count FROM Entity{where} "
            f"ORDER BY mention_count DESC SKIP {offset} LIMIT {limit}", params=params)  # nosec B608 -- where is from _filters()-style fixed fragments; offset/limit are int()-coerced and clamped right above
    total = (await client.query(db, f"SELECT count(*) AS total FROM Entity{where}", params=params))  # nosec B608 -- same where
    return {"entities": [_clean(r) for r in rows],
            "total": total[0].get("total", 0) if total else 0,
            "limit": limit, "offset": offset}


async def get_entity(client: ArcadeDBClient, branch_id: str, name: str) -> dict | None:
    """One Entity vertex plus its outgoing and incoming RELATION edges."""
    db = await _ensure_ready(client, branch_id)
    seed_id = await _resolve_entity_id(client, db, name)  # not `WHERE name = :n` -- see _resolve_entity_id
    if seed_id is None:
        return None
    verts = await client.query(
        db, "SELECT entity_id, name, type, description, mention_count "
            "FROM Entity WHERE entity_id = :id", params={"id": seed_id})
    if not verts:
        return None
    out_e = await client.query(
        db, "SELECT relation, inV().name AS to_name, inV().entity_id AS to_id, confidence "
            "FROM RELATION WHERE outV().name = :n", params={"n": name})
    in_e = await client.query(
        db, "SELECT relation, outV().name AS from_name, outV().entity_id AS from_id, confidence "
            "FROM RELATION WHERE inV().name = :n", params={"n": name})
    # Dedup by (relation, to_id)/(relation, from_id) -- same reasoning as
    # graph_search()'s edge dedup: index_relationship() now gives independent
    # sources their own edge for the same fact (see its docstring), so this
    # raw per-edge query can return what looks like duplicate rows for one
    # relationship. Last write wins on confidence, matching graph_search().
    out_dedup: dict[tuple, dict] = {}
    for e in out_e:
        e = _clean(e)
        out_dedup[(e.get("relation"), e.get("to_id"))] = e
    in_dedup: dict[tuple, dict] = {}
    for e in in_e:
        e = _clean(e)
        in_dedup[(e.get("relation"), e.get("from_id"))] = e
    return {"entity": _clean(verts[0]),
            "outgoing": list(out_dedup.values()),
            "incoming": list(in_dedup.values())}


async def co_occurring_entities(client: ArcadeDBClient, branch_id: str, name: str, limit: int = 20) -> dict | None:
    """Entities that most often co-occur with the named entity (CO_OCCURS_WITH,
    ranked by weight -- see graph_query.co_occurring_entities's docstring for
    why not count(r)). Resolves name -> entity_id the same guarded way
    get_entity() does, not a direct `WHERE name = :n` -- see _resolve_entity_id."""
    db = await _ensure_ready(client, branch_id)
    seed_id = await _resolve_entity_id(client, db, name)
    if seed_id is None:
        return None
    others = await graph_query.co_occurring_entities(client, branch_id, seed_id, limit=limit)
    return {"entity_id": seed_id, "co_occurring": others}


async def raw_graph_query(client: ArcadeDBClient, branch_id: str, sql: str) -> list:
    """Run a raw, read-only SELECT against the user's DB (power-user escape hatch)."""
    db = await _ensure_ready(client, branch_id)
    if not is_read_only_select(sql):
        raise ValueError("only a single read-only SELECT statement is allowed")
    return [_clean(r) for r in await client.query(db, sql)]


async def hybrid_search(client: ArcadeDBClient, branch_id: str, req: SearchRequest) -> SearchResponse:
    t0 = time.perf_counter()
    db = await _ensure_ready(client, branch_id)
    te = time.perf_counter()
    qvec = (await embed_texts([req.query]))[0]
    embed_sec = time.perf_counter() - te
    bm25_params: dict = {}
    bm25_cond = _bm25_condition("Chunk", "text", req.query, "q", bm25_params)
    filter_params: dict = {}
    where = _filters(req, filter_params)
    # Widen the fusion pool before reranking, then truncate to the caller's
    # top_k after — mirrors module 17's own hybrid_search() (search_depth =
    # max(top_k*3, RERANK_DEPTH)).
    fusion_limit = max(req.top_k * 3, settings.rerank_depth)
    # `where` (status='active' by default, plus type/filename/etc.) pushed
    # into BOTH fuse() inputs, not applied as an outer post-filter -- the old
    # `){where}` post-filter let an archived Chunk occupy one of the RRF
    # inputs' own limited candidate slots (vectorNeighbors' {fusion_limit}
    # count, or the bm25_cond subquery competing for the same RRF rank
    # positions) before being discarded afterward, which can skew which
    # *active* chunks survive the fusion_limit cutoff, not just leak archived
    # rows into the final output. vectorNeighbors' filter option (a RID list
    # from a subquery) confirmed live on this ArcadeDB version -- see
    # vector_search() above for the exact `.rid`-projection syntax it needs,
    # and _rid_filter_matches()'s docstring for why a legitimately-empty
    # filter needs its own pre-check before this query runs at all.
    sql = (f"SELECT {_PAYLOAD}, @rid FROM (SELECT expand(vector.fuse("  # nosec B608 -- _PAYLOAD fixed constant, fusion_limit is max() of a typed int and a settings value, where from _filters()
           f"vectorNeighbors('Chunk[embedding]', :qvec, {fusion_limit}, "
           f"{{'filter': (SELECT @rid AS rid FROM Chunk WHERE {where}).rid}}), "
           f"(SELECT FROM Chunk WHERE {bm25_cond} AND {where}), "
           f"{{'fusion':'RRF','limit':{fusion_limit}}})))")
    # Source gets its own, separate RRF fusion (its own vector index, its own
    # BM25 index) -- not merged into the SQL above (vectorNeighbors/
    # SEARCH_INDEX are both type-specific, no single query spans two vertex
    # types). The two already-fused pools are concatenated and handed to the
    # cross-encoder rerank below together, which naturally picks the true
    # top_k regardless of which pool a candidate came from -- no separate
    # RRF-of-RRFs merge step needed, the rerank step already does that job
    # for the Chunk-only pool today.
    src_bm25_params: dict = {}
    src_bm25_cond = _bm25_condition("Source", "summary", req.query, "q", src_bm25_params)
    src_filter_params: dict = {}
    src_where = _source_filters(req, src_filter_params)
    src_sql = (f"SELECT {_SOURCE_PAYLOAD}, @rid FROM (SELECT expand(vector.fuse("  # nosec B608 -- same guarantee as sql above
              f"vectorNeighbors('Source[embedding]', :qvec, {fusion_limit}, "
              f"{{'filter': (SELECT @rid AS rid FROM Source WHERE {src_where}).rid}}), "
              f"(SELECT FROM Source WHERE {src_bm25_cond} AND {src_where}), "
              f"{{'fusion':'RRF','limit':{fusion_limit}}})))")
    tq = time.perf_counter()
    # Both fuse() branches above have a vectorNeighbors half, so a
    # legitimately-empty filter needs the same _rid_filter_matches() guard
    # as vector_search() -- otherwise the empty RID subquery makes
    # vectorNeighbors ignore the filter and leak unfiltered candidates into
    # the RRF fusion even though the BM25 half of the same fuse() call
    # correctly contributes nothing for that filter.
    rows: list = []
    if _include_chunk(req) and await _rid_filter_matches(client, db, "Chunk", where, filter_params):
        params = {"qvec": qvec, **bm25_params, **filter_params}
        rows = await client.query(db, sql, params=params)
    src_rows: list = []
    if _include_source(req) and await _rid_filter_matches(client, db, "Source", src_where, src_filter_params):
        src_params = {"qvec": qvec, **src_bm25_params, **src_filter_params}
        src_rows = await client.query(db, src_sql, params=src_params)
    # Named to match module 17's `fusion_sec` — the closest honest match.
    # ArcadeDB does vector retrieval + BM25 retrieval + RRF fusion inside one
    # query, unlike module 17 (separate OpenSearch/Qdrant calls it can time
    # individually as bm25_sec/vector_sec, then a distinct fusion_sec step),
    # so there is no real bm25_sec/vector_sec split here to report.
    fusion_sec = time.perf_counter() - tq

    tr = time.perf_counter()
    results = await rerank(req.query, _results(rows + src_rows, rank_score=True), req.top_k)
    rerank_sec = time.perf_counter() - tr

    return SearchResponse(results=results,
                          timing={"total_sec": round(time.perf_counter() - t0, 6),
                                  "embed_sec": round(embed_sec, 6), "fusion_sec": round(fusion_sec, 6),
                                  "rerank_sec": round(rerank_sec, 6)})
