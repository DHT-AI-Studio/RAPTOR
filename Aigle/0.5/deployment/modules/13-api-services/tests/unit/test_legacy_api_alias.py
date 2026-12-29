"""
Unit tests for LegacyApiAliasMiddleware (app/middlewares/legacy_api_alias.py).

Covers a real 500 found live on a deployed host: a /api/0.3/asset/filedownload/...
request whose asset_path contains non-ASCII characters (e.g. a CJK filename,
decoded by the ASGI server before this middleware sees scope["path"]) crashed
every such request. The middleware put that decoded, non-ASCII path straight
into the "Link" response header; MutableHeaders.append() encodes header
values as latin-1, so any character outside latin-1 raised UnicodeEncodeError
for every response -- not a 400/404 for that one asset, every aliased
request whose path needed any non-ASCII percent-decoding.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_legacy_api_alias.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.middlewares.legacy_api_alias import LegacyApiAliasMiddleware
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _app(seen_paths: list) -> FastAPI:
    app = FastAPI()
    app.add_middleware(LegacyApiAliasMiddleware, canonical_prefix="/api/0.5/")

    @app.get("/api/0.5/asset/filedownload/{asset_path:path}/{version_id}")
    def download(asset_path: str, version_id: str):
        seen_paths.append(asset_path)
        return {"ok": True}

    return app


def test_ascii_legacy_path_is_aliased_with_deprecation_headers():
    seen: list = []
    res = TestClient(_app(seen)).get("/api/0.3/asset/filedownload/video/mp4/plain_name/abc123")
    assert res.status_code == 200 and seen == ["video/mp4/plain_name"]
    assert res.headers["deprecation"] == "true"
    assert res.headers["link"] == '</api/0.5/asset/filedownload/video/mp4/plain_name/abc123>; rel="successor-version"'


def test_non_ascii_legacy_path_does_not_crash_the_response():
    """The real bug: a CJK filename used to raise UnicodeEncodeError inside
    the Link header, turning every such request into a 500."""
    seen: list = []
    res = TestClient(_app(seen)).get("/api/0.3/asset/filedownload/video/mp4/%E8%BC%9D%E9%81%94/abc123")
    assert res.status_code == 200 and seen == ["video/mp4/輝達"]
    assert res.headers["link"] == '</api/0.5/asset/filedownload/video/mp4/%E8%BC%9D%E9%81%94/abc123>; rel="successor-version"'


def test_unaliased_group_passes_through_unchanged():
    seen: list = []
    app = _app(seen)

    @app.get("/api/0.3/other/{rest:path}")
    def other(rest: str):
        return {"rest": rest}

    res = TestClient(app).get("/api/0.3/other/x")
    assert res.status_code == 200 and "link" not in res.headers


# ── BF05-27 (27-6): /api/0.4 is aliased too ─────────────────────────────────────


def _multi_app() -> FastAPI:
    """Canonical /api/0.5/* routes in several groups, including ones 0.3 never had."""
    app = FastAPI()
    app.add_middleware(LegacyApiAliasMiddleware, canonical_prefix="/api/0.5/")
    for group in ("chat", "memory", "gdpr", "mcp", "personal-db", "moderation", "metrics"):
        app.add_api_route(f"/api/0.5/{group}/ping", lambda g=group: {"group": g}, methods=["GET"])
    return app


@pytest.mark.parametrize("group", ["chat", "memory", "gdpr", "mcp", "personal-db", "moderation", "metrics"])
def test_api_0_4_is_aliased_for_every_group_with_deprecation_headers(group):
    res = TestClient(_multi_app()).get(f"/api/0.4/{group}/ping")
    assert res.status_code == 200 and res.json() == {"group": group}
    assert res.headers["deprecation"] == "true"
    assert res.headers["link"] == f'</api/0.5/{group}/ping>; rel="successor-version"'


def test_api_0_4_non_ascii_path_does_not_crash_the_response():
    seen: list = []
    res = TestClient(_app(seen)).get("/api/0.4/asset/filedownload/video/mp4/%E8%BC%9D%E9%81%94/abc123")
    assert res.status_code == 200 and seen == ["video/mp4/輝達"]
    assert res.headers["link"] == '</api/0.5/asset/filedownload/video/mp4/%E8%BC%9D%E9%81%94/abc123>; rel="successor-version"'


def test_api_0_3_stays_limited_to_its_six_groups():
    client = TestClient(_multi_app())
    assert client.get("/api/0.3/chat/ping").status_code == 200
    for group in ("memory", "gdpr", "mcp"):
        res = client.get(f"/api/0.3/{group}/ping")
        assert res.status_code == 404 and "link" not in res.headers, group


def test_other_versions_and_the_canonical_path_are_untouched():
    client = TestClient(_multi_app())
    for path in ("/api/0.2/chat/ping", "/api/0.6/chat/ping", "/api/0.40/chat/ping", "/api/0.4chat/ping"):
        assert client.get(path).status_code == 404, path
    canonical = client.get("/api/0.5/chat/ping")
    assert canonical.status_code == 200 and "deprecation" not in canonical.headers


def test_a_group_the_gateway_does_not_serve_still_404s_under_0_4():
    res = TestClient(_multi_app()).get("/api/0.4/nope/ping")
    assert res.status_code == 404


def test_a_version_is_never_aliased_to_itself():
    app = FastAPI()
    app.add_middleware(LegacyApiAliasMiddleware, canonical_prefix="/api/0.4/")
    app.add_api_route("/api/0.4/chat/ping", lambda: {"ok": True}, methods=["GET"])
    client = TestClient(app)
    res = client.get("/api/0.4/chat/ping")
    assert res.status_code == 200 and "deprecation" not in res.headers
    assert client.get("/api/0.3/chat/ping").status_code == 200  # 0.3 is still aliased to 0.4
