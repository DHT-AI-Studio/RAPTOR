"""The gateway's access line: the client address, and X-Forwarded-For as sent (unverified)."""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.middlewares.logging import RequestLoggingMiddleware
from fastapi import APIRouter, FastAPI, Request
from fastapi.testclient import TestClient

app = FastAPI()
app.add_middleware(RequestLoggingMiddleware)


@app.get("/me")
def me(request: Request):
    request.state.user = {"sub": "user-123"}
    return {"ok": True}


@app.get("/items/{item_id}")
def item(item_id: str):
    return {"id": item_id}


@app.get("/ping")
@app.get("/health")
@app.get("/api/0.5/health/ready")
@app.get("/metrics")
def ping():
    return {"ok": True}


router = APIRouter()


@router.get("/files/{asset_path:path}/{version_id}")
def file(asset_path: str, version_id: str):
    return {}


app.include_router(router, prefix="/api/0.5/asset")
client = TestClient(app)


def _access(caplog):
    return [m for m in caplog.messages if m.startswith("access ")]


def test_every_forwarded_for_value_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    r = client.get("/ping?token=secret", headers=[("X-Forwarded-For", "198.51.100.7"),
                                                  ("X-Forwarded-For", "203.0.113.9")])
    [line] = _access(caplog)
    assert line.startswith('access client=testclient xff="198.51.100.7, 203.0.113.9" user=- "GET /ping" 200 ')
    assert f"request_id={r.headers['X-Request-ID']} route=/ping " in line
    assert "secret" not in line


def test_without_forwarded_for_xff_is_a_dash(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    client.get("/nowhere")
    [line] = _access(caplog)
    assert line.startswith('access client=testclient xff="-" user=- "GET /nowhere" 404 ')



def test_a_signed_in_request_logs_its_sub(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    client.get("/me")
    [line] = _access(caplog)
    assert line.startswith('access client=testclient xff="-" user=user-123 "GET /me" 200 ')



def test_route_bytes_and_user_agent_end_the_line(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    r = client.get("/items/abc123", headers={"User-Agent": 'Bot/1.0 "x" ' + "a" * 300})
    [line] = _access(caplog)
    assert '"GET /items/abc123" 200 ' in line
    assert f" route=/items/{{item_id}} bytes={r.headers['content-length']} ua=\"Bot/1.0 'x' a" in line
    assert line.endswith('"') and len(line.split(' ua="', 1)[1]) == 201  # 200 characters, then the closing quote



def test_an_included_router_logs_its_prefix_in_the_route(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    client.get("/api/0.5/asset/files/video/mp4/clip/v1")
    [line] = _access(caplog)
    assert " route=/api/0.5/asset/files/{asset_path:path}/{version_id} " in line


def test_an_unmatched_route_and_a_missing_user_agent_are_dashes(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    client.get("/nowhere", headers={"User-Agent": ""})
    [line] = _access(caplog)
    assert line.endswith(' route=- bytes=22 ua="-"')


def test_a_quote_in_forwarded_for_cannot_end_the_field(caplog):
    caplog.set_level(logging.INFO, logger="gateway.request")
    client.get("/ping", headers={"X-Forwarded-For": '1.2.3.4" client=evil'})
    [line] = _access(caplog)
    assert line.startswith("access client=testclient xff=\"1.2.3.4' client=evil\" ")


@pytest.mark.parametrize("path", ["/health", "/api/0.5/health/ready", "/metrics"])
def test_probes_and_scrapes_have_no_access_line(caplog, path):
    caplog.set_level(logging.INFO, logger="gateway.request")
    client.get(path, headers={"X-Forwarded-For": "198.51.100.7"})
    assert _access(caplog) == []
