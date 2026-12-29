"""
BF05-14 / VIE01-439: guardrail strict mode has an explicit outage policy.

Before: a Guardrail Service failure -- network error, timeout, non-2xx, malformed
decision -- was read as `allow` on every guarded route, even with
GATEWAY_GUARDRAIL_MODE=strict. Now:

  * GATEWAY_GUARDRAIL_ON_FAILURE=closed (default): 503 guardrail_unavailable, the route
    never runs;
  * routes in GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES (or on_failure=open): degraded -- pass
    unscreened, WARNING "screening SKIPPED", counted;
  * every check is counted in gateway_guardrail_checks_total{route,direction,outcome,reason}.

Covers every input entry point in GATEWAY_GUARDRAIL_ROUTES through the real app, and the
MCP tool-call path: module 27's tools reach the platform only through these gateway
routes, with the request shapes below (from 27-mcp-server/app/tools/*.py). Output-check
outages are in test_guardrail_middleware.py, next to that file's output-check helpers.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_guardrail_fail_closed.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import json
import logging

import httpx
import pytest
from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.main import app
from app.middlewares import guardrail as gr_mw
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

V = get_settings().api_version
AUTH = {"Authorization": "Bearer fake"}
# raise_server_exceptions=False: in degraded/allow cases the route really runs, and its
# downstream services don't exist here -- what matters is that screening let it through.
client = TestClient(app, raise_server_exceptions=False)

# (guardrail_routes key, gateway path, request kwargs) -- one per guarded input entry point.
ENTRY_POINTS = [
    ("/chat/completions", "/chat/completions",
     {"json": {"model": "m", "messages": [{"role": "user", "content": "hello"}]}}),
    ("/a2a/query", "/a2a/query", {"json": {"question": "hello", "top_k": 5, "mode": "direct"}}),
    ("/chat/chat", "/chat/chat", {"json": {"message": "hello"}}),
    ("/search/hybrid", "/search/hybrid", {"json": {"query": "hello"}}),
    ("/search/vector", "/search/vector", {"json": {"query": "hello"}}),
    ("/search/bm25", "/search/bm25", {"json": {"query": "hello"}}),
    ("/search/tkg", "/search/tkg", {"json": {"query": "hello"}}),
    ("/search/graphrag", "/search/graphrag", {"json": {"query": "hello"}}),
    ("/search/video_search", "/search/video_search", {"json": {"query": "hello"}}),
    ("/memory/multimedia/search", "/memory/multimedia/search", {"json": {"query": "hello", "top_k": 5}}),
    ("/docagent/process", "/docagent/process",
     {"data": {"task": "qa", "options": json.dumps({"question": "hello"})}}),
]

# MCP tool (module 27) -> the gateway route and body it actually sends.
MCP_TOOL_CALLS = [
    ("raptor_chat", "/chat/chat", "/chat/chat", {"message": "hello", "session_id": "s-1"}),
    ("raptor_a2a_direct", "/a2a/query", "/a2a/query", {"question": "hello", "top_k": 5, "mode": "direct"}),
    ("raptor_a2a_agent", "/a2a/query", "/a2a/query", {"question": "hello", "top_k": 5, "mode": "agent"}),
    ("raptor_query_orchestrate", "/a2a/query", "/a2a/query", {"question": "hello", "top_k": 10, "mode": "direct"}),
    ("raptor_search", "/search/hybrid", "/search/hybrid", {"query": "hello", "top_k": 5}),
    ("raptor_search_bm25", "/search/bm25", "/search/bm25", {"query": "hello", "top_k": 5}),
    ("raptor_search_vector", "/search/vector", "/search/vector", {"query": "hello", "top_k": 5}),
    ("raptor_video_search", "/search/video_search", "/search/video_search",
     {"query": "hello", "top_k": 5, "candidate_multiplier": 3, "score_threshold": 0.0}),
    ("raptor_graph_query", "/search/graphrag", "/search/graphrag",
     {"query": "hello", "max_depth": 2, "limit": 10, "strategy": "auto"}),
    ("raptor_tkg_query", "/search/tkg", "/search/tkg", {"query": "hello", "max_depth": 2, "limit": 10}),
    ("raptor_memory_multimedia_search", "/memory/multimedia/search", "/memory/multimedia/search",
     {"query": "hello", "top_k": 5}),
]

FAILURES = {
    "timeout": httpx.ReadTimeout("timed out"),
    "backend_down": httpx.ConnectError("connection refused"),
    "http_503": (503, {"error": "guardrail_unavailable"}),
    "http_500": (500, {"detail": "boom"}),
    "not_json": (200, "<html>bad gateway</html>"),
    "not_an_object": (200, ["allow"]),
    "unknown_decision": (200, {"decision": "maybe"}),
    "redact_without_text": (200, {"decision": "redact", "categories": ["S1"]}),
    "categories_not_a_list": (200, {"decision": "block", "categories": "S1"}),
}
REASONS = {"timeout": "timeout", "backend_down": "unreachable", "http_503": "http_status",
           "http_500": "http_status", "not_json": "malformed", "not_an_object": "malformed",
           "unknown_decision": "malformed", "redact_without_text": "malformed",
           "categories_not_a_list": "malformed"}


class _Decide:
    """Stands in for module 23 behind service_identity.send_with_service_auth: answers
    `answer` -- an exception to raise, (status, body) or a decision dict -- and records calls."""

    def __init__(self):
        self.answer = {"decision": "allow", "categories": []}
        self.calls: list[dict] = []

    async def send(self, send, settings=None):
        self.calls.append({})
        if isinstance(self.answer, BaseException):
            raise self.answer
        status, body = self.answer if isinstance(self.answer, tuple) else (200, self.answer)
        request = httpx.Request("POST", "http://fake-guardrail:8026/guardrail/policy/decide")
        if isinstance(body, str):
            return httpx.Response(status, text=body, request=request)
        return httpx.Response(status, json=body, request=request)


@pytest.fixture
def decide(monkeypatch):
    fake = _Decide()
    monkeypatch.setattr(gr_mw.service_identity, "send_with_service_auth", fake.send)
    settings = get_settings()
    for name, value in (("gr_enabled", True), ("guardrail_url", "http://fake-guardrail:8026"),
                        ("guardrail_mode", "strict"), ("guardrail_on_failure", "closed"),
                        ("guardrail_fail_open_routes", [])):
        monkeypatch.setattr(settings, name, value)

    async def _user():
        return {"sub": "jwt-verified-user-1"}

    previous = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = _user
    yield fake
    if previous is None:
        app.dependency_overrides.pop(get_current_user, None)
    else:
        app.dependency_overrides[get_current_user] = previous


def _count(route, outcome, reason, direction="input"):
    return REGISTRY.get_sample_value("gateway_guardrail_checks_total", {
        "route": route, "direction": direction, "outcome": outcome, "reason": reason}) or 0.0


def _post(path, headers=None, **kwargs):
    return client.post(f"/api/{V}{path}", headers={**AUTH, **(headers or {})}, **kwargs)


def _unavailable_reason(r) -> str:
    """The 503 problem document (VIE01-442); returns its `reason`."""
    body = r.json()
    assert body["type"] == "urn:raptor:error:guardrail_unavailable" and body["status"] == 503, body
    return body["reason"]


# ── every input entry point fails closed ─────────────────────────────────────

@pytest.mark.parametrize("key,path,kwargs", ENTRY_POINTS, ids=[e[0] for e in ENTRY_POINTS])
@pytest.mark.parametrize("failure", ["timeout", "backend_down", "unknown_decision"])
def test_every_entry_point_fails_closed(decide, caplog, key, path, kwargs, failure):
    decide.answer = FAILURES[failure]
    before = _count(key, "failed_closed", REASONS[failure])
    with caplog.at_level(logging.WARNING, logger=gr_mw.__name__):
        r = _post(path, **kwargs)
    assert r.status_code == 503, r.text
    assert _unavailable_reason(r) == REASONS[failure]
    assert len(decide.calls) == 1                     # it was screened, and only screening ran
    assert _count(key, "failed_closed", REASONS[failure]) == before + 1
    assert any("failing CLOSED" in rec.getMessage() and key in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("failure", list(FAILURES))
def test_every_failure_kind_fails_closed(decide, failure):
    decide.answer = FAILURES[failure]
    r = _post("/search/bm25", json={"query": "hello"})
    assert r.status_code == 503
    assert _unavailable_reason(r) == REASONS[failure]


# ── degraded mode is explicit and visible ────────────────────────────────────

@pytest.mark.parametrize("key,path,kwargs", ENTRY_POINTS, ids=[e[0] for e in ENTRY_POINTS])
def test_fail_open_route_is_degraded_and_counted(decide, caplog, monkeypatch, key, path, kwargs):
    monkeypatch.setattr(get_settings(), "guardrail_fail_open_routes", [key])
    decide.answer = FAILURES["timeout"]
    before = _count(key, "skipped_degraded", "timeout")
    with caplog.at_level(logging.WARNING, logger=gr_mw.__name__):
        r = _post(path, **kwargs)
    assert not (r.status_code == 503 and "guardrail_unavailable" in r.text)
    assert _count(key, "skipped_degraded", "timeout") == before + 1
    assert any("screening SKIPPED" in rec.getMessage() for rec in caplog.records)


def test_global_open_policy_degrades_every_route(decide, monkeypatch):
    monkeypatch.setattr(get_settings(), "guardrail_on_failure", "open")
    decide.answer = FAILURES["backend_down"]
    before = _count("/search/graphrag", "skipped_degraded", "unreachable")
    r = _post("/search/graphrag", json={"query": "hello"})
    assert not (r.status_code == 503 and "guardrail_unavailable" in r.text)
    assert _count("/search/graphrag", "skipped_degraded", "unreachable") == before + 1


def test_fail_open_list_only_affects_the_listed_routes(decide, monkeypatch):
    monkeypatch.setattr(get_settings(), "guardrail_fail_open_routes", ["/search/bm25"])
    decide.answer = FAILURES["timeout"]
    assert _post("/search/vector", json={"query": "hello"}).status_code == 503


def test_audit_mode_never_blocks_but_counts_the_skip(decide, monkeypatch):
    monkeypatch.setattr(get_settings(), "guardrail_mode", "audit")
    decide.answer = FAILURES["backend_down"]
    settings = get_settings()

    import asyncio
    before = _count("/search/bm25", "skipped_audit", "unreachable")
    asyncio.run(gr_mw.GuardrailMiddleware._audit(settings, "hello", "rid", "/search/bm25"))
    assert _count("/search/bm25", "skipped_audit", "unreachable") == before + 1


# ── successful checks are counted too (coverage = checks that ran, not wiring) ─

@pytest.mark.parametrize("answer,outcome,status", [
    ({"decision": "block", "categories": ["S1"]}, "block", 422),
    ({"decision": "redact", "redacted_content": "[x]", "categories": []}, "redact", None),
    ({"decision": "allow", "categories": []}, "allow", None),
])
def test_decisions_are_counted(decide, answer, outcome, status):
    decide.answer = answer
    before = _count("/search/bm25", outcome, "none")
    r = _post("/search/bm25", json={"query": "hello"})
    if status is not None:
        assert r.status_code == status
    assert _count("/search/bm25", outcome, "none") == before + 1


# ── the MCP tool-call path (module 27 -> module 13) ──────────────────────────

@pytest.mark.parametrize("tool,key,path,body", MCP_TOOL_CALLS, ids=[t[0] for t in MCP_TOOL_CALLS])
def test_mcp_tool_call_is_screened(decide, tool, key, path, body):
    decide.answer = {"decision": "block", "categories": ["S1"]}
    r = _post(path, json=body)
    assert r.status_code == 422, (tool, r.text)
    assert r.json()["type"] == "urn:raptor:error:content_policy_violation"
    assert len(decide.calls) == 1


@pytest.mark.parametrize("tool,key,path,body", MCP_TOOL_CALLS, ids=[t[0] for t in MCP_TOOL_CALLS])
@pytest.mark.parametrize("failure", ["timeout", "backend_down", "not_json"])
def test_mcp_tool_call_fails_closed(decide, tool, key, path, body, failure):
    decide.answer = FAILURES[failure]
    r = _post(path, json=body)
    assert r.status_code == 503, (tool, r.text)
    _unavailable_reason(r)


def test_mcp_tool_call_cannot_skip_screening_with_x_internal(decide):
    """X-Internal is stripped at ingress (IngressHeaderStripMiddleware), so a tool call
    -- or anyone else -- sending it is still screened."""
    decide.answer = {"decision": "block", "categories": ["S1"]}
    r = _post("/chat/chat", json={"message": "hello"}, headers={"X-Internal": "true"})
    assert r.status_code == 422
    assert len(decide.calls) == 1


# ── settings and startup ─────────────────────────────────────────────────────

def test_outage_policy_defaults_are_fail_closed(monkeypatch):
    monkeypatch.delenv("GATEWAY_GUARDRAIL_ON_FAILURE", raising=False)
    monkeypatch.delenv("GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES", raising=False)
    s = Settings(_env_file=None)
    assert s.guardrail_on_failure == "closed"
    assert s.guardrail_fail_open_routes == []


def test_outage_policy_env(monkeypatch):
    monkeypatch.setenv("GATEWAY_GUARDRAIL_ON_FAILURE", "open")
    monkeypatch.setenv("GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES", '["/search/bm25", "/search/tkg"]')
    s = Settings(_env_file=None)
    assert s.guardrail_on_failure == "open"
    assert s.guardrail_fail_open_routes == ["/search/bm25", "/search/tkg"]


def test_unknown_fail_open_route_warns_and_policy_is_logged(caplog, monkeypatch):
    monkeypatch.setattr(get_settings(), "guardrail_fail_open_routes", ["/search/bm25", "/serach/typo"])
    with caplog.at_level(logging.INFO, logger=gr_mw.__name__):
        gr_mw.warn_on_unknown_configured_routes()
    text = caplog.text
    assert "GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES lists /serach/typo" in text
    assert "/search/bm25 " not in text.split("FAIL_OPEN_ROUTES lists")[-1].split("\n")[0]
    assert "on_failure=closed" in text


def test_successful_decision_is_validated_not_trusted():
    for bad in (["allow"], {"decision": "ALLOW"}, {"decision": "redact"}, {"decision": "block", "categories": "S1"}):
        with pytest.raises(ValueError):
            gr_mw._validated_decision(bad)
    assert gr_mw._validated_decision({"decision": "warn"}) == {"decision": "warn"}
