"""TMP-10 (P09): contract fields survive every hop of the write path, and the read path returns them.

Kafka entry -> _map_temporal_fact -> the writer's date properties; a "since X" extraction -> an ongoing end
confirmed by the source's publish day; the v2 response's interval and provenance.
"""
from __future__ import annotations

from app.services import kafka_consumer, temporal_backfill
from app.services.graph_indexer import fact_dates
from app.services.temporal_normalize import (
    normalize_fact_dates,
    parse_bound,
    with_ongoing_end,
)

TZ = "UTC"
DAY = 86_400_000

ENTRY = {"fact_id": "f1", "entity": "Hugo Barra", "entity_id": "hb", "relation": "served", "value": "as VP",
         "time_start": "2008", "time_end": None, "chunk_id": "c1", "source_version_id": "v1",
         "date_text": "since 2008", "source_sentence": "Since 2008, Hugo Barra has served as VP.",
         "evidence_offsets": {"date": [0, 10]}, "extent": "span", "anchor": "since", "links": [{"relation": "after",
         "other": "f0"}], "media_start_ms": "1000", "media_end_ms": 2000, "extractor_version": "x1",
         "end_state": "ongoing", "confirmed_active_at": "2019-05-01"}


def test_kafka_entry_keeps_every_contract_field():
    req = kafka_consumer._map_temporal_fact(ENTRY)
    assert (req.date_text, req.source_sentence, req.extent, req.anchor) == \
        ("since 2008", "Since 2008, Hugo Barra has served as VP.", "span", "since")
    assert req.evidence_offsets == '{"date":[0,10]}' and req.links == '[{"relation":"after","other":"f0"}]'
    assert (req.media_start_ms, req.media_end_ms, req.extractor_version) == (1000, 2000, "x1")
    assert (req.end_state, req.confirmed_active_at) == ("ongoing", "2019-05-01")


def test_kafka_entry_with_only_v1_fields_is_unchanged():
    req = kafka_consumer._map_temporal_fact({"fact_id": "f", "entity": "X", "relation": "r", "value": "v", "time_start": "2010",
                                             "end_state": "maybe", "confirmed_active_at": 123})
    assert req.date_text is None and req.end_state is None and req.confirmed_active_at is None


def test_since_is_an_ongoing_end_confirmed_by_the_source():
    d = fact_dates("2008", None, "ongoing", "2019-05-01", TZ)
    assert (d["e_state"], d["e_lo"], d["e_hi"]) == ("ongoing", None, None)
    assert d["confirmed_active_at"] == parse_bound("2019-05-01", TZ).lo_ms
    assert d["time_end"] is None and d["quarantine_reason"] is None


def test_ongoing_without_a_confirmation_guesses_no_bound():
    d = fact_dates("2008", None, "ongoing", None, TZ)
    assert (d["e_state"], d["confirmed_active_at"]) == ("ongoing", None)
    assert fact_dates("2008", None, "ongoing", "not a date", TZ)["confirmed_active_at"] is None


def test_the_start_must_not_be_after_the_confirmation():
    narrowed = fact_dates("2019", None, "ongoing", "2019-05-01", TZ)              # partly after: narrowed
    assert narrowed["s_hi"] == parse_bound("2019-05-01", TZ).lo_ms and narrowed["e_state"] == "ongoing"
    wrong = fact_dates("2020", None, "ongoing", "2019-05-01", TZ)                 # wholly after: quarantined
    assert (wrong["e_state"], wrong["confirmed_active_at"], wrong["requires_reextraction"]) == ("unknown", None, True)
    assert "confirmed_active_at is before time_start" in wrong["quarantine_reason"]


def test_only_a_start_without_an_end_can_be_ongoing():
    assert fact_dates("2008", "2013", "ongoing", "2019-05-01", TZ)["e_state"] == "known"
    assert fact_dates(None, None, "ongoing", "2019-05-01", TZ)["e_state"] == "unknown"
    assert fact_dates("2008", None, None, "2019-05-01", TZ) == {**normalize_fact_dates("2008", None, TZ),
                                                                 "confirmed_active_at": None, "confirmed_active_hi": None}


def test_the_confirmation_keeps_its_precision():
    day, month = fact_dates("2008", None, "ongoing", "2019-05-01", TZ), fact_dates("2008", None, "ongoing", "2019-05", TZ)
    assert (day["confirmed_active_at"], day["confirmed_active_hi"]) == (parse_bound("2019-05-01", TZ).lo_ms,
                                                                        parse_bound("2019-05-01", TZ).hi_ms)
    assert month["confirmed_active_hi"] == parse_bound("2019-05", TZ).hi_ms
    assert fact_dates("2008", None, "ongoing", None, TZ)["confirmed_active_hi"] is None
    assert fact_dates("2020", None, "ongoing", "2019-05-01", TZ)["confirmed_active_hi"] is None    # quarantined: not ongoing


def test_backfill_keeps_an_ongoing_end():
    confirmed = parse_bound("2019-05-01", TZ).lo_ms
    row = {"fact_id": "f", "time_start": "2008-01-01", "time_end": None, "time_start_raw": "2008",
           "time_end_raw": None, "migration_version": "old", "e_state": "ongoing", "confirmed_active_at": confirmed}
    props = temporal_backfill.normalize_legacy_row(row, TZ)
    assert props["e_state"] == "ongoing" and set(props) == set(temporal_backfill._DATE_PROPS)
    assert props == {k: with_ongoing_end(normalize_fact_dates("2008", None, TZ), confirmed)[k] for k in props}


def test_extraction_writes_since_as_ongoing_confirmed_by_the_publish_day():
    from app.services import temporal_jobs
    from app.temporal.extract import Segment, extract
    accepted, _ = extract([Segment("c00", "Since 2008, Hugo Barra has served as Android's product spokesperson.")])
    since = [c for c in accepted if c.kind == "since"]
    assert since, accepted
    [req] = temporal_jobs.fact_requests("v1", since[:1], {}, published="2019-05-01")
    assert (req.time_end, req.end_state, req.confirmed_active_at) == (None, "ongoing", "2019-05-01")
    [unpublished] = temporal_jobs.fact_requests("v1", since[:1], {})
    assert (unpublished.end_state, unpublished.confirmed_active_at) == ("ongoing", None)
    assert req.fact_id == unpublished.fact_id               # one assertion: a publish day found later updates it
    dated, _ = extract([Segment("c01", "Android Inc. was founded in Palo Alto, California, in October 2003.")])
    assert temporal_jobs.fact_requests("v1", dated[:1], {}, published="2019-05-01")[0].end_state is None
