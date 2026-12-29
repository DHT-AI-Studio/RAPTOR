"""
P16: a reference event travels from Module 18's plan to Module 25 as TKG contract v2, a resolved one
leads the triples, and an unresolved one is explained instead of summarised.

Run from the 21-agent-protocol/ directory:
    python -m pytest tests/unit/test_tkg_reference.py -v
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "agents"))

import pipeline
import tkg_agent
from models import TKGRequest


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _module25(monkeypatch, reply):
    sent = []

    class Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None, headers=None):
            sent.append((url, json))
            return _Response({} if url.endswith("/internal/db/init") else reply)

    monkeypatch.setattr(tkg_agent.httpx, "Client", Client)
    return sent


def test_module18_reference_is_kept_on_the_plan(monkeypatch):
    class Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            return _Response({"modes": ["TKG"], "reference": "Google acquired Android",
                              "reference_relations": ["after"]})

    monkeypatch.setattr(pipeline.httpx, "AsyncClient", Client)
    plan = asyncio.run(pipeline._build_plan_from_module18("q"))
    assert (plan.reference, plan.reference_relations) == ("Google acquired Android", ["after"])


ACQ = {"fact_id": "f-acq", "entity": "Google", "relation": "acquired", "value": "Android Inc.",
       "time_start": "2005-07-01", "when": "2005-07"}


def test_a_resolved_reference_is_sent_as_v2_and_leads_the_triples(monkeypatch):
    sent = _module25(monkeypatch, {"subgraph_edges": [], "reference": {"status": "resolved", "fact": ACQ},
                                   "temporal_facts": [
                                       {"entity": "T-Mobile G1", "relation": "was released", "value": "phone",
                                        "when": "2008-10-22", "allen": {"reference": {"relations": ["after"],
                                                                                      "certainty": "certain"}}},
                                       {"entity": "key employees", "relation": "joined", "value": "Google",
                                        "when": "2005-07", "allen": {"reference": {"relations": ["before", "after"],
                                                                                   "certainty": "possible"}}}]})
    prompts = []
    monkeypatch.setattr(tkg_agent, "_summarise", lambda q, t: prompts.append(t) or "summary")
    result = tkg_agent._do_tkg(TKGRequest(query="what happened after Google acquired Android", branch_id="b1",
                                          reference="Google acquired Android", reference_relations=["after"]))
    body = next(b for url, b in sent if url.endswith("/personal/search/tkg"))
    assert (body["version"], body["reference"], body["reference_relations"]) == (
        2, {"text": "Google acquired Android"}, ["after"])
    assert result.triples[0]["reference"] and result.triples[0]["when"] == "2005-07"
    assert [tkg_agent._maybe(t) for t in result.triples] == ["", "", " [possibly]"]


def test_a_reference_without_relations_is_not_sent(monkeypatch):
    sent = _module25(monkeypatch, {"subgraph_edges": [], "temporal_facts": []})
    tkg_agent._do_tkg(TKGRequest(query="after 2011", time_start="2012-01-01", branch_id="b1",
                                 reference="x", reference_relations=None))
    body = next(b for url, b in sent if url.endswith("/personal/search/tkg"))
    assert "reference" not in body and body["window"] == {"start": "2012-01-01", "end": None}


# ── TMP-10 (P09): always contract v2, Module 18's request as the base ──────────

def test_module_18s_v2_request_is_sent_as_its_base():
    contract = {"version": 2, "timezone": "Asia/Taipei", "match": "overlaps", "keywords": ["Google"],
                "window": {"start": "2010-01-01T00:00:00.000+08:00", "end": "2010-12-31T23:59:59.999+08:00"},
                "reference": {"text": "Google acquired Android"}, "reference_relations": ["after"],
                "sort": "time", "limit": 999, "query": "not this"}            # never taken from the plan
    body = tkg_agent.tkg_body(TKGRequest(query="What was Google doing in 2010?", contract=contract,
                                         entity="Google", source_filter=["v1"], time_start="ignored"))
    assert body == {"version": 2, "query": "What was Google doing in 2010?", "max_depth": 2, "limit": 50,
                    "score_threshold": 0.3, "sort": "relevance", "timezone": "Asia/Taipei", "match": "overlaps",
                    "keywords": ["Google"], "window": contract["window"], "reference": contract["reference"],
                    "reference_relations": ["after"], "entity": "Google", "source_filter": ["v1"]}


def test_a_fallback_plan_gets_the_same_v2_shape():
    body = tkg_agent.tkg_body(TKGRequest(query="q", time_start="2012-01-01", keywords=["Nexus"], match="inside",
                                         reference="Google acquired Android", reference_relations=["after"]))
    assert body == {"version": 2, "query": "q", "max_depth": 2, "limit": 50, "score_threshold": 0.3,
                    "sort": "relevance", "window": {"start": "2012-01-01", "end": None}, "keywords": ["Nexus"],
                    "match": "inside", "reference": {"text": "Google acquired Android"},
                    "reference_relations": ["after"]}


def test_the_plan_from_module_18_carries_its_tkg_request(monkeypatch):
    tkg = {"version": 2, "timezone": "Asia/Taipei", "match": "inside"}
    reply = {"modes": ["TKG"], "sort_by": "relevance", "tkg": tkg}

    class Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            return _Response(reply)

    monkeypatch.setattr(pipeline.httpx, "AsyncClient", Client)
    plan = asyncio.run(pipeline._build_plan_from_module18("q"))
    assert plan.tkg == tkg and "tkg" in plan.modes
    reply["tkg"] = "not a request"
    assert asyncio.run(pipeline._build_plan_from_module18("q")).tkg is None


def test_a_fact_only_possibly_inside_the_window_is_marked_and_the_summary_is_told_why(monkeypatch):
    sure = {"subject": "A", "predicate": "r", "object": "x", "allen": {"vs_window": ["during"], "certainty": "certain"}}
    maybe = {"subject": "B", "predicate": "r", "object": "y", "allen": {"vs_window": ["during", "overlaps"],
                                                                        "certainty": "possible"}}
    assert [tkg_agent._maybe(t) for t in (sure, maybe, {"allen": None})] == ["", " [possibly]", ""]

    sent = []

    class Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None):
            sent.append(json["messages"][0]["content"])
            return _Response({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(tkg_agent.httpx, "Client", Client)
    tkg_agent._summarise("q", [sure, maybe])
    tkg_agent._summarise("q", [sure])
    assert "B --[r]--> y [possibly]" in sent[0] and "never state it as certain" in sent[0]
    assert "[possibly]" not in sent[1]
