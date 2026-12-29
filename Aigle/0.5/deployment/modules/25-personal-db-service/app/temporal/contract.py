"""TKG contract v2 (temporal plan §5.9, P08 / P09): request checks, ranking and cursor pagination.

A request with `"version": 2` gets
  - **strict checking**: unknown fields, and fields of the plan's contract this deployment does not serve
    (V2_UNSUPPORTED: see `capabilities()`), are refused by name instead of ignored; `as_of` must be a
    readable date or timestamp; a
    `reference` (P16) must be well formed and come with its `reference_relations`;
  - **ranking over the whole result** (`sort`: `time`, or `relevance` -- every match is scored, never
    only the first `limit`), then **keyset pagination**: `limit` facts and a `cursor` naming the last one.
    Facts written between two pages are neither skipped nor repeated, and a cursor only works for the
    query it came from. `complete` is true only on a page with nothing after it.
A request without `version` (v1) is untouched -- Module 21 and older clients keep today's behaviour.

Pure: no I/O.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import zoneinfo
from typing import Any

from app.core.config import settings
from app.models.graph_search import V2_UNSUPPORTED, TKGRequest
from app.services.temporal_normalize import DateParseError, parse_bound
from app.temporal.allen import RELATIONS

CONTRACT_VERSIONS = (1, 2)
SORTS = ("time", "relevance")
TIMELINES = ("world",)


class ContractError(ValueError):
    """A v2 request this deployment refuses: `code` and the offending names, for a structured 400."""

    def __init__(self, code: str, detail: dict[str, Any]):
        super().__init__(code)
        self.code, self.detail = code, detail

    def body(self) -> dict[str, Any]:
        return {"error": self.code, **self.detail}


def check_v2(req: TKGRequest) -> None:
    """Refuse what a v2 request asks for but this deployment would not do. Raises ContractError."""
    unknown = sorted((req.model_extra or {}).keys())
    if unknown:
        raise ContractError("UNKNOWN_FIELDS", {"fields": unknown})
    unsupported = [f for f in V2_UNSUPPORTED if getattr(req, f) not in (None, [], {})]
    if req.timeline_id not in (None, *TIMELINES):
        unsupported.append("timeline_id")
    if unsupported:
        raise ContractError("UNSUPPORTED_FEATURES", {"features": unsupported,
                                                     "see": "/personal/temporal/capabilities"})
    if req.window is not None and (req.time_start or req.time_end):
        raise ContractError("CONFLICTING_FIELDS", {"fields": ["window", "time_start/time_end"]})
    if req.timezone:
        try:
            zoneinfo.ZoneInfo(req.timezone)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError) as exc:
            raise ContractError("INVALID_TIMEZONE", {"timezone": req.timezone}) from exc
    check_reference(req)
    check_source_filter(req)
    as_of_ms(req)


def as_of_ms(req: TKGRequest, tz: str | None = None) -> int | None:
    """The request's `as_of` as UTC ms -- the start of a date, the instant of a timestamp -- or None when it
    has none. Raises INVALID_AS_OF for anything else."""
    if req.as_of is None:
        return None
    try:
        bound = parse_bound(req.as_of, tz or req.timezone or settings.temporal_default_timezone) \
            if isinstance(req.as_of, str) and req.as_of.strip() else None
    except (DateParseError, zoneinfo.ZoneInfoNotFoundError, ValueError):
        bound = None
    if bound is None:
        raise ContractError("INVALID_AS_OF", {"as_of": req.as_of, "expected": "an ISO date or timestamp"})
    return bound.lo_ms


MAX_SOURCE_FILTER = 100


def check_source_filter(req: TKGRequest) -> None:
    """P21: `source_filter` is a non-empty list of source version ids -- the scope a question about
    particular sources (ingest_and_query) is answered from."""
    sf = req.source_filter
    if sf is None:
        return
    if not (isinstance(sf, list) and 0 < len(sf) <= MAX_SOURCE_FILTER
            and all(isinstance(v, str) and v.strip() for v in sf)):
        raise ContractError("INVALID_SOURCE_FILTER", {"expected": "a list of 1 to 100 source version ids"})


def check_reference(req: TKGRequest) -> None:
    """P16: `reference` is {"fact_id": str} or {"text": str}, and comes with a non-empty list of Allen
    relation names -- there is no default meaning of "relative to X"."""
    ref, rels = req.reference, req.reference_relations
    if ref is None and rels is None:
        return
    if ref is None or rels is None:
        raise ContractError("INCOMPLETE_REFERENCE", {"fields": ["reference", "reference_relations"]})
    if not (isinstance(ref, dict) and len(ref) == 1 and next(iter(ref)) in ("fact_id", "text")
            and isinstance(next(iter(ref.values())), str) and next(iter(ref.values())).strip()):
        raise ContractError("INVALID_REFERENCE", {"expected": [{"fact_id": "str"}, {"text": "str"}]})
    if not (isinstance(rels, list) and rels and all(r in RELATIONS for r in rels)):
        raise ContractError("INVALID_REFERENCE_RELATIONS", {"allowed": list(RELATIONS)})


def window_of(req: TKGRequest) -> tuple[str | None, str | None]:
    """The window as (start, end) whichever form the request used."""
    if req.window is not None:
        return req.window.start, req.window.end
    return req.time_start, req.time_end


# ---------------------------------------------------------------- ranking

_STOP = {"a", "an", "and", "the", "of", "in", "on", "at", "to", "for", "what", "who", "when", "did", "do", "does",
         "was", "were", "is", "are", "be", "been", "how", "which", "between", "after", "before", "since", "until",
         "during", "with", "by", "from", "happen", "happened", "doing", "about"}
_WORD = re.compile(r"[a-z0-9][a-z0-9'.+-]*")
_HAN_RUN = re.compile(r"[㐀-䶿一-鿿]+")


def query_terms(*texts: str | None) -> list[str]:
    """The query's words: Latin words (lower-cased, minus function words and years) and, for Chinese, every
    two-character piece of each run of Han characters (an unsegmented question still matches)."""
    terms: list[str] = []
    for text in texts:
        t = (text or "").casefold()
        terms += [w.strip(".'") for w in _WORD.findall(t) if w.strip(".'") not in _STOP and not re.fullmatch(r"\d{4}", w)]
        for run in _HAN_RUN.findall(t):
            terms += [run] if len(run) < 2 else [run[i:i + 2] for i in range(len(run) - 1)]
    return list(dict.fromkeys(t for t in terms if t))


def relevance(fact: dict[str, Any], terms: list[str]) -> float:
    """How well a fact answers the query's words: a word naming its subject counts 3, its relation or value 2,
    its source sentence or evidence 1; averaged over the words. Deterministic, and computed for every match."""
    if not terms:
        return 0.0
    fields = ((3.0, fact.get("entity")), (2.0, f"{fact.get('relation') or ''} {fact.get('value') or ''}"),
              (1.0, f"{fact.get('source_sentence') or ''} {fact.get('evidence') or ''}"))
    score = 0.0
    for term in terms:
        score += max((w for w, text in fields if term in (text or "").casefold()), default=0.0)
    return round(score / len(terms), 6)


START_KEY = "_start_ms"     # set by tkg_search on every v2 match, dropped from the response


def time_key(fact: dict[str, Any]) -> list:
    """Dated facts first, by the earliest instant the start can be (UTC ms, so facts on one day keep
    their clock order), then fact_id."""
    start = fact.get(START_KEY)
    return [start is None, start if start is not None else 0, fact.get("fact_id") or ""]


# ---------------------------------------------------------------- pagination

def fingerprint(req: TKGRequest) -> str:
    """What a cursor is bound to: the request minus `cursor` and `limit` (a page size may change)."""
    body = req.model_dump(exclude={"cursor", "limit"}, mode="json")
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def encode_cursor(key: list | None, fp: str, scan: list | None = None, before: int = 0) -> str:
    """`k`: the last key shown; `s` (relevance): the start of the slice being ranked; `n`: how many
    matches lie before this cursor's read, so `total` still counts every match."""
    body: dict[str, Any] = {"k": key, "q": fp}
    if scan is not None:
        body["s"] = scan
    if before:
        body["n"] = before
    raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode(cursor: str, fp: str) -> dict[str, Any]:
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        if not (isinstance(data, dict) and "k" in data and "q" in data):
            raise ValueError("not a TKG cursor")
    except (ValueError, TypeError) as exc:
        raise ContractError("INVALID_CURSOR", {"cursor": cursor}) from exc
    if data["q"] != fp:
        raise ContractError("CURSOR_FOR_ANOTHER_QUERY", {"cursor": cursor})
    return data


def decode_cursor(cursor: str, fp: str) -> list:
    return _decode(cursor, fp)["k"]


def scan_after(req: TKGRequest) -> list | None:
    """The time key this page's candidate read starts after (exclusive), or None for the start.

    Candidates are read in time-key order, at most the budget per read (P08). With `sort: time` the
    page's own key is that position. With `sort: relevance` a cursor carries the start of the slice it
    ranks (`s`): when one read can't take every candidate, each budget-sized slice is ranked in turn."""
    if not req.cursor:
        return None
    data = _decode(req.cursor, fingerprint(req))
    return data["k"] if (req.sort or "time") == "time" else data.get("s")


def page(facts: list[dict[str, Any]], req: TKGRequest,
         cut: list | None = None) -> tuple[list[dict[str, Any]], str | None, int | None]:
    """(this page, the next page's cursor or None, how many matched -- None when the read was cut).

    *facts* are the matches of this read; *cut* is the time key the read stopped at when the budget ran
    out (None: it took every candidate). Every fact is ranked first; the page is what follows the
    cursor's key. A page that ends the read but not the candidates still gets a cursor -- truncation is
    never reported as a complete result."""
    sort = req.sort or "time"
    fp = fingerprint(req)
    data = _decode(req.cursor, fp) if req.cursor else {"k": None}
    if sort == "relevance":
        terms = query_terms(req.query, req.entity, *(req.keywords or []))
        keyed = [([-relevance(f, terms), *time_key(f)], f) for f in facts]
    else:
        keyed = [(time_key(f), f) for f in facts]
    keyed.sort(key=lambda kf: kf[0])
    if data["k"] is not None:
        keyed = [kf for kf in keyed if kf[0] > data["k"]]
    size = max(1, req.limit)
    chunk = keyed[:size]
    slice_start = data.get("s") if req.cursor else None
    before = int(data.get("n") or 0)                      # matches before this read (earlier pages / slices)
    if len(keyed) > size:                                 # more in what this read took
        if sort == "time":
            nxt = encode_cursor(chunk[-1][0], fp, before=before + len(chunk))
        else:
            nxt = encode_cursor(chunk[-1][0], fp, slice_start, before)
    elif cut is not None:                                 # the read ended here, the candidates did not
        if sort == "time":
            nxt = encode_cursor(cut, fp, before=before + len(keyed))
        else:
            nxt = encode_cursor(None, fp, cut, before + len(facts))
    else:
        nxt = None
    after = len(keyed) if sort == "time" else len(facts)  # time: what follows the cursor; relevance: the slice
    return [f for _, f in chunk], nxt, (before + after if cut is None else None)
