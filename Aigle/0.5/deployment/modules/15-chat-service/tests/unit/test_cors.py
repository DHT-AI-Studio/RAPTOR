"""BF05-27 (27-3): the chat service allows cross-origin browser calls only from listed origins.

It used to send allow_origins=["*"] together with allow_credentials=True. Now CORS_ALLOW_ORIGINS
lists the origins; empty (the default) means no CORS headers at all, and "*" is never accepted.

Run from the 15-chat-service/ directory:
    python -m pytest tests/unit/test_cors.py -v
"""
import logging
import os
import sys

os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434/v1")

_MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(_MODULE_ROOT, "src"))
sys.path.insert(0, _MODULE_ROOT)

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.core.config import cors_origins, settings
from src.main import app as real_app
from src.main import configure_cors

LISTED = "https://app.example.com"
OTHER = "https://evil.example"


def _app(raw: str) -> TestClient:
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    configure_cors(app, raw)
    return TestClient(app)


def _preflight(client: TestClient, origin: str):
    return client.options("/ping", headers={"Origin": origin, "Access-Control-Request-Method": "GET"})


@pytest.mark.parametrize("raw, expected", [
    ("", []),
    ("   ", []),
    ("https://a.example", ["https://a.example"]),
    (" https://a.example , https://b.example/ ,, https://a.example", ["https://a.example", "https://b.example"]),
    ("*", []),
    ("https://a.example,*", ["https://a.example"]),
])
def test_cors_origins_parsing(raw, expected):
    assert cors_origins(raw) == expected


def test_a_wildcard_is_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        assert cors_origins("*") == []
    assert "ignoring '*'" in caplog.text


def test_default_setting_is_empty():
    assert settings.CORS_ALLOW_ORIGINS == ""


def test_the_real_app_sends_no_cors_headers_by_default():
    client = TestClient(real_app)
    for headers in ({"Origin": OTHER}, {"Origin": "*"}):
        r = client.get("/health", headers=headers)
        assert r.status_code == 200
        assert not [h for h in r.headers if h.lower().startswith("access-control-")]
    assert "access-control-allow-origin" not in _preflight(client, OTHER).headers


def test_a_listed_origin_gets_cors_headers_with_credentials():
    client = _app(LISTED)
    r = client.get("/ping", headers={"Origin": LISTED})
    assert r.headers["access-control-allow-origin"] == LISTED
    assert r.headers["access-control-allow-credentials"] == "true"
    p = _preflight(client, LISTED)
    assert p.status_code == 200
    assert p.headers["access-control-allow-origin"] == LISTED


def test_an_unlisted_origin_gets_no_cors_headers():
    client = _app(LISTED)
    r = client.get("/ping", headers={"Origin": OTHER})
    assert "access-control-allow-origin" not in r.headers
    assert "access-control-allow-origin" not in _preflight(client, OTHER).headers
    assert _preflight(client, OTHER).status_code == 400


@pytest.mark.parametrize("raw", ["*", "*,https://app.example.com"])
def test_a_wildcard_never_becomes_a_wildcard_response(raw):
    client = _app(raw)
    r = client.get("/ping", headers={"Origin": OTHER})
    assert r.headers.get("access-control-allow-origin") not in ("*", OTHER)


def test_no_origins_adds_no_middleware():
    app = FastAPI()
    assert configure_cors(app, "") == []
    assert not app.user_middleware
