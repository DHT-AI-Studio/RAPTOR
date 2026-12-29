"""BF05-17 / VIE01-442: every error the gateway produces is one problem document
(type, title, status, detail, request_id), served as application/problem+json, and never carries
what a downstream service or a parser said.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_problem_document.py -v

Real-app cases go through TestClient(app); the rest use a small app with the gateway's own
exception handlers, so a route can raise exactly the error under test.
"""
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document":"documents"}')
os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://auth:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://keycloak:8080")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pytest
from app.core.config import get_settings
from app.core.problem import (
    current_request_id,
    from_http_exception_detail,
    proxy_json_response,
    upstream_http_exception,
    upstream_status,
)
from app.main import app
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

V = get_settings().api_version
MEMBERS = {"type", "title", "status", "detail", "request_id"}

client = TestClient(app)


def _is_problem(resp, status):
    body = resp.json()
    assert resp.status_code == status
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert MEMBERS <= set(body)
    assert body["status"] == status
    assert isinstance(body["detail"], str) and body["detail"]
    return body


# --- the real gateway ---

def test_unknown_route_is_a_problem_document():
    body = _is_problem(client.get(f"/api/{V}/no-such-route"), 404)
    assert body["type"] == "about:blank" and body["title"] == "Not Found"


def test_request_id_is_the_callers_x_request_id():
    resp = client.get(f"/api/{V}/no-such-route", headers={"X-Request-ID": "req-442"})
    assert _is_problem(resp, 404)["request_id"] == "req-442"
    assert resp.headers["X-Request-ID"] == "req-442"


def test_generated_request_id_matches_the_response_header():
    resp = client.get(f"/api/{V}/no-such-route")
    assert _is_problem(resp, 404)["request_id"] == resp.headers["X-Request-ID"]


def test_missing_token_is_401_with_its_bearer_challenge():
    resp = client.get(f"/api/{V}/aiml/models/local")
    _is_problem(resp, 401)
    assert resp.headers["WWW-Authenticate"] == "Bearer"


# --- the gateway's handlers on a small app ---

mini = FastAPI()
mini.exception_handlers.update(app.exception_handlers)


class Body(BaseModel):
    name: str
    size: int


@mini.post("/validate")
def _validate(body: Body):
    return body


@mini.get("/plain")
def _plain():
    raise HTTPException(status_code=409, detail="Already exists")


@mini.get("/structured")
def _structured():
    raise HTTPException(status_code=429, detail={"error": "quota_exceeded", "scope": "aiml_download",
                                                 "limit_per_hour": 3}, headers={"Retry-After": "60"})


@mini.get("/list-detail")
def _list_detail():
    raise HTTPException(status_code=400, detail=[{"internal": "shape"}])


@mini.get("/openai-style")
def _openai_style():
    raise HTTPException(status_code=502, detail={"error": {"code": "structured_output_error",
                                                           "message": "raw upstream text"}})


@mini.get("/downstream")
def _downstream():
    request = httpx.Request("GET", "http://raptor-internal-service:9999/secret")
    response = httpx.Response(500, text="Traceback ... password=hunter2", request=request)
    raise httpx.HTTPStatusError("boom", request=request, response=response)


@mini.get("/crash")
def _crash():
    raise RuntimeError("database at 10.0.0.5 refused: password=hunter2")


def _upstream(status, body="Traceback ... password=hunter2", headers=None):
    request = httpx.Request("GET", "http://raptor-internal-service:9999/secret")
    content = body if isinstance(body, str) else None
    response = httpx.Response(status, text=content, json=None if content is not None else body,
                              headers=headers, request=request)
    raise httpx.HTTPStatusError("boom", request=request, response=response)


@mini.get("/upstream/{status}")
def _upstream_status_route(status: int):
    _upstream(status, headers={"Retry-After": "30"})


@mini.get("/upstream-coded")
def _upstream_coded():
    _upstream(404, {"detail": {"error": {"code": "model_not_found", "message": "no model hunter2"}}})


@mini.get("/upstream-coded-upper")
def _upstream_coded_upper():
    _upstream(422, {"error": {"code": "UNKNOWN_FIELDS", "message": "x"}})


@mini.get("/upstream-flat/{status}")
def _upstream_flat(status: int):
    _upstream(status, {"error": "consent_required" if status == 403 else "model_limits_not_configured",
                       "message": "internal detail hunter2"})


@mini.get("/upstream-flat-401")
def _upstream_flat_401():
    _upstream(401, {"error": "invalid_api_key", "message": "x"})


@mini.get("/unreachable/{kind}")
def _unreachable(kind: str):
    request = httpx.Request("GET", "http://10.0.0.5:8800/x")
    exc = {"timeout": httpx.ReadTimeout, "connect": httpx.ConnectError, "dropped": httpx.RemoteProtocolError}[kind]
    raise exc("10.0.0.5:8800 said no", request=request)


@mini.get("/proxy/{status}")
def _proxy(status: int, request: Request):
    return proxy_json_response(request, httpx.Response(status, json={"secret": "hunter2", "ok": status < 400}))


mini_client = TestClient(mini, raise_server_exceptions=False)


def test_plain_detail_is_kept_as_the_sentence():
    body = _is_problem(mini_client.get("/plain"), 409)
    assert body["detail"] == "Already exists" and body["type"] == "about:blank"


def test_structured_detail_becomes_type_and_members():
    resp = mini_client.get("/structured")
    body = _is_problem(resp, 429)
    assert body["type"] == "urn:raptor:error:quota_exceeded"
    assert body["scope"] == "aiml_download" and body["limit_per_hour"] == 3
    assert body["detail"] == "Too Many Requests"
    assert resp.headers["Retry-After"] == "60"


def test_unknown_detail_shapes_are_not_shown():
    body = _is_problem(mini_client.get("/list-detail"), 400)
    assert body["detail"] == "Bad Request" and "internal" not in str(body)


def test_openai_style_detail_keeps_only_its_code():
    body = _is_problem(mini_client.get("/openai-style"), 502)
    assert body["type"] == "urn:raptor:error:structured_output_error"
    assert "raw upstream text" not in str(body)


def test_validation_errors_say_where_but_not_the_submitted_value():
    body = _is_problem(mini_client.post("/validate", json={"name": "secret-value", "size": "big"}), 422)
    assert body["type"] == "urn:raptor:error:validation_error"
    assert body["errors"] == [{"loc": ["body", "size"], "msg": body["errors"][0]["msg"], "type": "int_parsing"}]
    assert "secret-value" not in str(body) and "big" not in str(body)


def test_downstream_error_is_502_and_its_body_only_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="gateway.errors"):
        resp = mini_client.get("/downstream", headers={"X-Request-ID": "req-down"})
    body = _is_problem(resp, 502)
    assert body["type"] == "urn:raptor:error:upstream_error" and body["request_id"] == "req-down"
    assert "hunter2" not in resp.text and "raptor-internal-service" not in resp.text
    assert "req-down" in caplog.text and "hunter2" in caplog.text


def test_unhandled_exception_is_a_generic_500(caplog):
    with caplog.at_level(logging.ERROR, logger="gateway.errors"):
        resp = mini_client.get("/crash", headers={"X-Request-ID": "req-crash"})
    body = _is_problem(resp, 500)
    assert body["type"] == "urn:raptor:error:internal_error"
    assert "hunter2" not in resp.text and "10.0.0.5" not in resp.text
    assert "req-crash" in caplog.text
    assert resp.headers["X-Request-ID"] == "req-crash"     # header set even outside the logging middleware


@pytest.mark.parametrize("detail, expected", [
    ("Plain", ("Plain", None, {})),
    ({"error": "X", "message": "Said", "extra": 1}, ("Said", "X", {"extra": 1})),
    ({"error": "X", "detail": "Said"}, ("Said", "X", {})),
    ({"error": {"code": "c", "message": "m"}}, (None, "c", {})),
    ([1, 2], (None, None, {})),
    (None, (None, None, {})),
])
def test_from_http_exception_detail(detail, expected):
    assert from_http_exception_detail(detail) == expected


# --- section B: services behind the gateway (VIE01-442) ---

@pytest.mark.parametrize("upstream, expected", [(400, 400), (401, 502), (403, 403), (404, 404), (409, 409),
                                                (422, 422), (429, 429), (500, 502), (502, 502), (503, 503),
                                                (504, 504)])
def test_upstream_status_mapping(upstream, expected):
    assert upstream_status(upstream) == expected


@pytest.mark.parametrize("upstream, expected, code", [(404, 404, None), (401, 502, "upstream_error"),
                                                      (500, 502, "upstream_error"),
                                                      (503, 503, "upstream_unavailable"),
                                                      (504, 504, "upstream_timeout")])
def test_upstream_error_keeps_the_status_but_never_the_body(upstream, expected, code, caplog):
    with caplog.at_level(logging.INFO, logger="gateway.errors"):
        resp = mini_client.get(f"/upstream/{upstream}", headers={"X-Request-ID": "req-up"})
    body = _is_problem(resp, expected)
    assert body["type"] == (f"urn:raptor:error:{code}" if code else "about:blank")
    assert "hunter2" not in resp.text and "raptor-internal-service" not in resp.text
    assert "req-up" in caplog.text and "hunter2" in caplog.text
    assert ("Retry-After" in resp.headers) == (expected == 503)


def test_an_upstream_error_code_is_kept_but_not_its_message():
    body = _is_problem(mini_client.get("/upstream-coded"), 404)
    assert body["type"] == "urn:raptor:error:model_not_found"
    assert "hunter2" not in str(body)


@pytest.mark.parametrize("kind, status", [("timeout", 504), ("connect", 503), ("dropped", 502)])
def test_unreachable_upstream_never_names_the_host(kind, status):
    resp = mini_client.get(f"/unreachable/{kind}")
    _is_problem(resp, status)
    assert "10.0.0.5" not in resp.text


@pytest.mark.parametrize("status", [200, 201])
def test_proxy_passes_a_success_through(status):
    resp = mini_client.get(f"/proxy/{status}")
    assert resp.status_code == status and resp.json()["secret"] == "hunter2"


def test_proxy_turns_a_failure_into_a_problem_document():
    resp = mini_client.get("/proxy/500")
    _is_problem(resp, 502)
    assert "hunter2" not in resp.text


def test_service_layer_logs_against_the_current_request_id(caplog):
    token = current_request_id.set("req-svc")
    try:
        with caplog.at_level(logging.WARNING, logger="gateway.errors"):
            exc = upstream_http_exception(httpx.Response(500, text="password=hunter2"))
    finally:
        current_request_id.reset(token)
    assert exc.status_code == 502 and "hunter2" not in str(exc.detail)
    assert "req-svc" in caplog.text and "hunter2" in caplog.text


def test_service_layer_keeps_a_structured_refusal_only_when_asked():
    resp = httpx.Response(400, json={"detail": {"error": "UNKNOWN_FIELDS", "fields": ["colour"]}})
    assert upstream_http_exception(resp, keep_structured=True).detail == {"error": "UNKNOWN_FIELDS",
                                                                          "fields": ["colour"]}
    # Not asked: only the code survives (as for any upstream code), never the field names.
    assert upstream_http_exception(resp).detail == {"error": "UNKNOWN_FIELDS",
                                                    "message": "An upstream service rejected the request"}


def test_uppercase_upstream_code_is_lifted_too():
    body = _is_problem(mini_client.get("/upstream-coded-upper"), 422)
    assert body["type"] == "urn:raptor:error:UNKNOWN_FIELDS"


@pytest.mark.parametrize(("status", "level"), [
    (404, logging.INFO), (409, logging.INFO), (401, logging.WARNING), (500, logging.WARNING), (503, logging.WARNING),
])
def test_routine_upstream_4xx_is_logged_at_info_failures_at_warning(caplog, status, level):
    with caplog.at_level(logging.INFO, logger="gateway.errors"):
        mini_client.get(f"/upstream/{status}")
    records = [r for r in caplog.records if r.getMessage().startswith("upstream error:")]
    assert [r.levelno for r in records] == [level]


# --- MCP agent registration: Module 27's 401 is about the caller's client credentials ---

@pytest.mark.parametrize(("upstream", "expected", "code"), [
    (400, 400, "urn:raptor:error:invalid_client"),   # wrong client_id/client_secret in the body
    (401, 400, "urn:raptor:error:invalid_client"),   # the same from an older Module 27
    (403, 403, "urn:raptor:error:client_id_not_allowed"),
    (409, 409, "urn:raptor:error:client_id_registered_by_another_user"),
    (503, 503, "urn:raptor:error:upstream_unavailable"),
    (500, 502, "urn:raptor:error:upstream_error"),     # Module 27 itself failing is still 502
])
def test_mcp_register_rejected_credentials_are_400_not_502(upstream, expected, code):
    from app.api.dependencies import get_current_user, get_http_client

    class _Client:
        async def post(self, url, **kw):
            return httpx.Response(upstream, json={"detail": "Client credential validation failed: hunter2"},
                                  request=httpx.Request("POST", url))

    app.dependency_overrides[get_current_user] = lambda: {"sub": "u1"}
    app.dependency_overrides[get_http_client] = lambda: _Client()
    try:
        r = TestClient(app).post(f"/api/{get_settings().api_version}/mcp/auth/register",
                                 json={"client_id": "agent", "client_secret": "wrong"},
                                 headers={"Authorization": "Bearer x"})
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_http_client, None)
    body = _is_problem(r, expected)
    assert body["type"] == code
    assert "hunter2" not in r.text


@pytest.mark.parametrize(("path", "status", "code"), [
    ("/upstream-flat/403", 403, "consent_required"),               # Module 35's flat shape
    ("/upstream-flat/503", 503, "model_limits_not_configured"),    # status kept -> code kept
    ("/upstream-flat-401", 502, "upstream_error"),                 # remapped -> service code dropped
])
def test_a_flat_upstream_code_is_kept_only_with_its_own_status(path, status, code):
    body = _is_problem(mini_client.get(path), status)
    assert body["type"] == f"urn:raptor:error:{code}"
    assert "hunter2" not in str(body)


# --- service layer: no exception text, consistent unreachable mapping ---

def test_temporal_ask_failure_never_returns_the_exception_text(monkeypatch):
    import asyncio

    from app.services import temporal_ingest

    def handler(request):
        raise httpx.ConnectError("[Errno 111] connect to raptor-agent-protocol:8030 refused")

    real = httpx.AsyncClient
    monkeypatch.setattr(temporal_ingest.httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(handler), **kw))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(temporal_ingest.ask("http://raptor-agent-protocol:8030", "q", "u1", None, None, 3))
    assert exc.value.status_code == 502 and exc.value.detail["error"] == "ANSWER_UNAVAILABLE"
    assert "raptor-agent-protocol" not in str(exc.value.detail)


@pytest.mark.parametrize(("error", "status"), [
    (httpx.ConnectError("refused 10.0.0.5"), 503),
    (httpx.ReadTimeout("timed out 10.0.0.5"), 504),
    (httpx.RemoteProtocolError("dropped 10.0.0.5"), 502),
])
def test_storage_unreachable_is_mapped_like_every_other_upstream(error, status):
    import asyncio
    import io

    from app.services.storage_service import StorageService, User
    from fastapi import UploadFile

    def handler(request):
        raise error

    service = StorageService(httpx.AsyncClient(transport=httpx.MockTransport(handler)), get_settings())
    files = [UploadFile(io.BytesIO(b"x"), filename="a.txt")]
    outcome = asyncio.run(service.upload_files_batch(files, None, None, User(user_id="u", branch_id="u")))
    assert [f["status_code"] for f in outcome["failures"]] == [status], outcome
    assert "10.0.0.5" not in str(outcome)
