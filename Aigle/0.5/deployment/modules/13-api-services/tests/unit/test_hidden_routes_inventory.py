"""BF05-27 / 27-2: every route missing from the OpenAPI document is listed in
hidden_routes_inventory.yaml (next to this file), and really enforces the auth class listed there.

If this fails because you added a hidden route: add it to the inventory with its auth class.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_hidden_routes_inventory.py -v
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# Same values as the other test files: settings are cached on first use.
os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pytest
import yaml  # in requirements.txt
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from app.routers import audio
from fastapi import APIRouter, FastAPI, WebSocket
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute
from starlette.testclient import WebSocketDenialResponse

INVENTORY_FILE = Path(__file__).with_name("hidden_routes_inventory.yaml")
ENTRIES = yaml.safe_load(INVENTORY_FILE.read_text(encoding="utf-8"))["routes"]
AUTH_CLASSES = {"public", "user", "admin", "service"}
KINDS = {"http", "websocket", "mount"}
_V = get_settings().api_version


def _walk(target: FastAPI):
    """(kind, method, path, path as the OpenAPI document writes it, include_in_schema) per route.

    Not a loop over app.routes: that holds one opaque object per include_router() call, not the
    routes inside. iter_route_contexts is what FastAPI builds the OpenAPI document from."""
    for ctx in iter_route_contexts(target.routes):
        route = ctx.original_route
        if isinstance(route, WebSocketRoute):
            yield "websocket", "", ctx.path, ctx.path_format, False
        elif isinstance(route, Mount):
            yield "mount", "", ctx.path, ctx.path_format, False
        else:
            assert ctx.path and ctx.methods, f"unknown kind of route, teach _walk about it: {route!r}"
            for method in ctx.methods:
                yield "http", method, ctx.path, ctx.path_format, ctx.include_in_schema


def _documented(target: FastAPI) -> set[tuple[str, str]]:
    return {(method.upper(), path) for path, item in target.openapi()["paths"].items() for method in item}


def hidden_routes(target: FastAPI) -> set[tuple[str, str, str]]:
    documented = _documented(target)
    return {(kind, method, path) for kind, method, path, doc_path, in_schema in _walk(target)
            if not in_schema or (method, doc_path) not in documented}


def _path(entry: dict) -> str:
    return entry["path"].replace("{version}", _V)


def _listed() -> list[tuple[str, str, str]]:
    return [(e["kind"], method, _path(e)) for e in ENTRIES for method in e.get("methods", [""])]


def _requests(*auth: str, kind: str = "http"):
    """One pytest param (method, concrete URL) per method of each entry in these auth classes."""
    return [pytest.param(method, e.get("example") or re.sub(r"\{[^}]+\}", "x", _path(e)),
                         id=f"{method or e['kind']} {e['path']}")
            for e in ENTRIES if e["auth"] in auth and e["kind"] == kind
            for method in e.get("methods", ["GET" if kind == "mount" else ""])]


# -- The inventory is complete and well-formed ---------------------------------------------------

@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: str(e.get("path")))
def test_entry_is_well_formed(entry):
    missing = [f for f in ("path", "kind", "module", "purpose", "auth", "gate") if not entry.get(f)]
    assert not missing, f"{entry.get('path')} misses {missing}"
    assert entry["auth"] in AUTH_CLASSES
    assert entry["kind"] in KINDS
    assert bool(entry.get("methods")) == (entry["kind"] == "http"), "methods: required for http, only for http"


def test_no_route_is_listed_twice():
    listed = _listed()
    assert sorted(listed) == sorted(set(listed))


def test_every_hidden_route_is_listed():
    missing = hidden_routes(app) - set(_listed())
    assert not missing, (f"hidden routes (not in the OpenAPI document) missing from {INVENTORY_FILE.name}; "
                         f"add each with its auth class: {sorted(missing)}")


def test_every_listed_route_still_exists_and_is_hidden():
    stale = set(_listed()) - hidden_routes(app)
    assert not stale, f"{INVENTORY_FILE.name} lists routes that are gone or now documented: {sorted(stale)}"


def test_the_walk_sees_every_documented_operation():
    """Guards the checks above: if a FastAPI upgrade hides routes from _walk, this fails instead
    of the inventory check quietly passing on fewer routes."""
    walked = {(method, doc_path) for _, method, _, doc_path, _ in _walk(app)}
    assert _documented(app) <= walked


def test_a_new_hidden_route_is_detected():
    """A hidden route in a nested router, a WebSocket and a mount are each reported; a documented
    route is not."""
    inner, outer, fresh = APIRouter(), APIRouter(), FastAPI(openapi_url=None)

    @inner.get("/secret/{item:path}", include_in_schema=False)
    def secret(item: str): ...

    @inner.get("/documented")
    def documented(): ...

    @inner.websocket("/ws")
    async def ws(websocket: WebSocket): ...

    outer.include_router(inner, prefix="/inner")
    fresh.include_router(outer, prefix="/outer")
    fresh.mount("/files", FastAPI())

    # openapi_url=None also turns off /docs and /redoc, so only the routes above exist.
    assert hidden_routes(fresh) == {
        ("http", "GET", "/outer/inner/secret/{item:path}"),
        ("websocket", "", "/outer/inner/ws"),
        ("mount", "", "/files"),
    }


# -- Each route enforces its auth class ----------------------------------------------------------

class _PoisonClient:
    """Stands in for httpx.AsyncClient: any use means a call went downstream without credentials."""

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def _poison(self, *args, **kwargs):
        raise AssertionError("downstream call attempted on a request that should have been refused")

    get = post = put = delete = patch = request = send = _poison

    def build_request(self, *args, **kwargs):
        raise AssertionError("downstream request built for a request that should have been refused")


class _PoisonRedis:
    """Only what the middlewares read; writing (what /admin/maintenance does) fails the test."""

    async def exists(self, key):
        return 0

    async def set(self, *args, **kwargs):
        raise AssertionError("Redis written by a request that should have been refused")

    delete = setex = set


@pytest.fixture
def client(monkeypatch):
    def poison_connect(*args, **kwargs):
        raise AssertionError("upstream WebSocket opened without a valid ticket")

    monkeypatch.setattr(httpx, "AsyncClient", _PoisonClient)
    monkeypatch.setattr(app.state, "http_client", _PoisonClient(), raising=False)
    monkeypatch.setattr(app.state, "redis_client", _PoisonRedis(), raising=False)
    monkeypatch.setattr(audio.websockets, "connect", poison_connect)
    # Off (the default) these routes answer 404 to everyone, which would say nothing about the token.
    monkeypatch.setattr(get_settings(), "maintenance_enabled", True)
    monkeypatch.setattr(get_settings(), "internal_admin_token", "the-real-secret")
    return TestClient(app, follow_redirects=False)


@pytest.mark.parametrize("method,url", _requests("user", "admin", "service"))
def test_non_public_route_refuses_a_request_without_credentials(client, method, url):
    status = client.request(method, url).status_code
    assert status in (401, 403), f"{method} {url} answered {status} without credentials"


@pytest.mark.parametrize("method,url", _requests("user", "admin", "service", kind="websocket"))
def test_non_public_websocket_is_refused_before_the_upgrade(client, method, url):
    with pytest.raises(WebSocketDenialResponse) as denied, client.websocket_connect(url):
        pass
    assert denied.value.status_code in (401, 403)


@pytest.mark.parametrize("method,url", _requests("admin"))
def test_admin_route_refuses_a_signed_in_user_without_the_role(client, monkeypatch, method, url):
    async def plain_user():
        return {"sub": "user-1", "realm_access": {"roles": ["user_basic"]}}

    monkeypatch.setitem(app.dependency_overrides, get_current_user, plain_user)
    assert client.request(method, url).status_code == 403


@pytest.mark.parametrize("method,url", _requests("public") + _requests("public", kind="mount"))
def test_public_route_needs_no_credentials(client, method, url):
    assert client.request(method, url).status_code == 200


def test_every_entry_has_an_auth_check():
    """No entry falls between the tests above, e.g. a non-public mount."""
    unchecked = [e["path"] for e in ENTRIES
                 if (e["auth"] == "public" and e["kind"] == "websocket")
                 or (e["auth"] != "public" and e["kind"] == "mount")
                 or (e["auth"] == "admin" and e["kind"] != "http")]
    assert not unchecked, f"add an auth test for: {unchecked}"
