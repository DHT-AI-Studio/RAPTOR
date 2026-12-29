"""BF05-27 (27-1): /docs and /redoc are served from files in the image, not from a CDN.

FastAPI's default pages load swagger-ui-dist, redoc, a favicon and web fonts from the internet, so
they stay blank offline and run unpinned third-party code. These tests check that the pages the
gateway serves reference only its own files, that every such file is there and is the pinned
copy listed in app/static/docs/VENDOR.md, and that nothing about the OpenAPI document changed.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_docs_self_hosted.py -v
"""
import hashlib
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)

_DOCS_DIR = Path(__file__).resolve().parents[2] / "app" / "static" / "docs"
_EXTERNAL_HOSTS = ("cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "fonts.googleapis.com",
                   "fonts.gstatic.com", "fastapi.tiangolo.com", "cdn.redoc.ly")
_REFERENCE = re.compile(r"""(?:src|href|url|spec-url)\s*[=:]\s*["']([^"']+)["']""")


def _references(html: str) -> list[str]:
    return _REFERENCE.findall(html)


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_page_is_public_and_points_only_at_the_gateway(path):
    r = client.get(path)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    refs = _references(r.text)
    assert refs, "the page references no scripts, styles or spec at all"
    for ref in refs:
        assert ref.startswith("/"), f"{path} references {ref!r}, which is not a path on this gateway"
        assert not ref.startswith("//"), f"{path} references the protocol-relative URL {ref!r}"
    for host in _EXTERNAL_HOSTS:
        assert host not in r.text
    assert re.search(r"https?://", r.text) is None


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_every_referenced_file_is_served(path):
    for ref in _references(client.get(path).text):
        r = client.get(ref)
        assert r.status_code == 200, f"{ref} -> {r.status_code}"
        assert r.content, f"{ref} is empty"


def test_swagger_ui_loads_the_spec_and_the_oauth2_redirect_from_the_gateway():
    page = client.get("/docs").text
    assert "url: '/openapi.json'" in page
    assert "oauth2RedirectUrl" in page and "/docs/oauth2-redirect" in page
    assert client.get("/docs/oauth2-redirect").status_code == 200


def test_redoc_loads_the_spec_from_the_gateway():
    assert 'spec-url="/openapi.json"' in client.get("/redoc").text.replace("'", '"')


def test_assets_are_served_with_usable_content_types():
    assert client.get("/docs-assets/swagger-ui-bundle.js").headers["content-type"].split(";")[0] in (
        "text/javascript", "application/javascript")
    assert client.get("/docs-assets/redoc.standalone.js").headers["content-type"].split(";")[0] in (
        "text/javascript", "application/javascript")
    assert client.get("/docs-assets/swagger-ui.css").headers["content-type"].startswith("text/css")
    assert client.get("/docs-assets/favicon.svg").headers["content-type"].startswith("image/svg+xml")


def test_the_page_follows_the_root_path_behind_a_proxy():
    r = TestClient(app, root_path="/gateway").get("/docs")
    assert "/gateway/docs-assets/swagger-ui-bundle.js" in r.text
    assert "url: '/gateway/openapi.json'" in r.text


def test_vendored_files_are_the_pinned_copies():
    manifest = dict(re.findall(r"\| `([^`]+\.(?:js|css))` \| `([0-9a-f]{64})` \|",
                               (_DOCS_DIR / "VENDOR.md").read_text(encoding="utf-8")))
    assert set(manifest) == {"swagger-ui-bundle.js", "swagger-ui.css", "redoc.standalone.js"}
    for name, expected in manifest.items():
        assert hashlib.sha256((_DOCS_DIR / name).read_bytes()).hexdigest() == expected, (
            f"{name} differs from VENDOR.md: re-vendor it from npm instead of editing it")


@pytest.mark.parametrize("name", ["LICENSE.swagger-ui", "LICENSE.redoc"])
def test_licences_ship_with_the_assets(name):
    assert (_DOCS_DIR / name).stat().st_size > 0


def test_docs_are_not_in_the_openapi_document_and_the_spec_is_unchanged():
    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    paths = spec.json()["paths"]
    assert not {"/docs", "/redoc", "/docs/oauth2-redirect"} & set(paths)
    assert not [p for p in paths if p.startswith("/docs-assets")]
    assert "/api/0.5/health" in paths


def test_the_root_route_still_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"
