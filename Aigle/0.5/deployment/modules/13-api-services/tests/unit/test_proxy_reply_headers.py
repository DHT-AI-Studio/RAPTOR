"""BF05-21: the DocAgent, A2A and Memory proxies pass the upstream reply back to the caller.
httpx has already decoded a gzip reply by then, so the upstream Content-Encoding and
Content-Length must not be passed on with the decoded body -- the caller would get plain
bytes labelled as gzip, with the compressed length.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_proxy_reply_headers.py -v
"""
import gzip
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from app.routers import agent_protocol, docagent, memory
from fastapi.testclient import TestClient

V = get_settings().api_version
PAYLOAD = {"answer": "財務報告", "items": list(range(40))}
RAW = json.dumps(PAYLOAD, ensure_ascii=False).encode()

# (router module, method, gateway path)
PROXIES = [
    (docagent, "POST", f"/api/{V}/docagent/process"),
    (agent_protocol, "GET", f"/api/{V}/a2a/agents"),
    (memory, "POST", f"/api/{V}/memory/compact/evaluate"),
]
IDS = ["docagent", "a2a", "memory"]


@pytest.fixture(autouse=True)
def _auth():
    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = lambda: {"sub": "verified"}
    yield
    if saved is None:
        app.dependency_overrides.pop(get_current_user, None)
    else:
        app.dependency_overrides[get_current_user] = saved


def _upstream(monkeypatch, module, *, gzipped):
    """Point the module's own `httpx` name at a real AsyncClient whose transport answers
    with RAW, gzip-compressed or not. Only that module sees the change."""
    body = gzip.compress(RAW) if gzipped else RAW
    headers = {"content-type": "application/json", "content-length": str(len(body)),
               "x-upstream": "kept"}
    if gzipped:
        headers["content-encoding"] = "gzip"

    def handle(request):
        return httpx.Response(200, headers=headers, content=body)

    real = httpx.AsyncClient
    fake = SimpleNamespace(**{n: getattr(httpx, n) for n in dir(httpx) if not n.startswith("_")})
    fake.AsyncClient = lambda *a, **kw: real(*a, transport=httpx.MockTransport(handle), **kw)
    monkeypatch.setattr(module, "httpx", fake)


@pytest.mark.parametrize("gzipped", [True, False], ids=["gzip", "plain"])
@pytest.mark.parametrize(("module", "method", "path"), PROXIES, ids=IDS)
def test_reply_body_and_headers_match(monkeypatch, module, method, path, gzipped):
    _upstream(monkeypatch, module, gzipped=gzipped)
    r = TestClient(app).request(method, path, json={}, headers={"Authorization": "Bearer x"})
    assert r.status_code == 200, r.text
    assert "content-encoding" not in r.headers
    assert r.headers["content-length"] == str(len(RAW))
    assert r.content == RAW
    assert r.json() == PAYLOAD
    assert r.headers["x-upstream"] == "kept"
