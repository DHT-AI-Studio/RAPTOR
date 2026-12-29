"""GB-22: module 07's startup registration must require both GUARDRAIL_URL and
the explicit enable flag -- not URL presence alone, or the coverage matrix
reports screened=true for a hook that never actually checks anything
(GUARDRAIL_URL/AIML_GUARDRAIL_ENABLED are deliberately independent switches,
see src/api/guardrail_hook.py's own docstring)."""
from __future__ import annotations

import sys
import types
from typing import ClassVar

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

# src.main pulls in datasets_api -> dataset_manager, whose module-level
# DatasetManager() singleton does real lakeFS/MLflow/HuggingFace config
# lookups at import time (conftest's config stub doesn't cover those keys,
# and nothing else in this suite needs the real thing) -- same sys.modules
# stub technique conftest.py already uses for src.core.config.
_fake_datasets_api = types.ModuleType("src.api.datasets_api")
_fake_datasets_api.router = APIRouter()
sys.modules.setdefault("src.api.datasets_api", _fake_datasets_api)

from src.main import app


class _FakeResponse:
    status_code = 200
    text = ""

    def raise_for_status(self) -> None:
        pass


class _FakeAsyncClient:
    calls: ClassVar[list[tuple[str, dict]]] = []
    headers_seen: ClassVar[list[dict]] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        pass

    async def post(self, url: str, json: dict, headers: dict | None = None) -> _FakeResponse:
        _FakeAsyncClient.calls.append((url, json))
        _FakeAsyncClient.headers_seen.append(headers or {})
        return _FakeResponse()


@pytest.fixture(autouse=True)
def _reset_calls(monkeypatch):
    _FakeAsyncClient.calls = []
    _FakeAsyncClient.headers_seen = []
    monkeypatch.delenv("PERMANENT_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("PERMANENT_MASTER_ADMIN_USER", raising=False)
    monkeypatch.setattr("src.main.httpx.AsyncClient", _FakeAsyncClient)
    monkeypatch.delenv("GUARDRAIL_URL", raising=False)
    monkeypatch.delenv("GUARDRAIL_ENABLED", raising=False)
    monkeypatch.delenv("AIML_GUARDRAIL_ENABLED", raising=False)


def test_no_registration_when_url_set_but_not_enabled(monkeypatch):
    """The exact bug this guards against: GUARDRAIL_URL populated (as module
    13 needs it to be, regardless of this hook) but AIML_GUARDRAIL_ENABLED
    explicitly turned off must NOT register -- the hook never calls out, so
    the matrix must say screened=false. (AIML_GUARDRAIL_ENABLED now defaults
    to true, so this needs an explicit override to exercise the off case.)"""
    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "false")
    with TestClient(app):
        pass
    assert _FakeAsyncClient.calls == []


def test_no_registration_when_enabled_but_no_url(monkeypatch):
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "true")
    with TestClient(app):
        pass
    assert _FakeAsyncClient.calls == []


def test_registers_when_both_url_and_enabled(monkeypatch):
    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "true")
    with TestClient(app):
        pass
    assert len(_FakeAsyncClient.calls) == 1
    url, body = _FakeAsyncClient.calls[0]
    assert url == "http://raptor-guardrail-service:8026/api/0.5/guardrail/integration/register"
    assert body == {"entry_point": "module_07_hook", "module": "07-ai-ml-services"}


def test_bare_guardrail_enabled_also_works(monkeypatch):
    """GUARDRAIL_ENABLED (bare) wins over AIML_GUARDRAIL_ENABLED when both are
    set -- same precedence guardrail_hook.py's own _enabled() documents."""
    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "false")
    monkeypatch.setenv("GUARDRAIL_ENABLED", "true")
    with TestClient(app):
        pass
    assert len(_FakeAsyncClient.calls) == 1


def test_registration_carries_the_service_token(monkeypatch):
    """CF-3 / GRD-X2: Module 23 may require a Bearer token on every route, registration included."""
    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "true")
    monkeypatch.setattr("src.main._guardrail_auth_headers", lambda: {"Authorization": "Bearer tok"})
    with TestClient(app):
        pass
    assert _FakeAsyncClient.headers_seen == [{"Authorization": "Bearer tok"}]


def test_client_is_created_before_registration_when_admin_credentials_are_set(monkeypatch):
    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "true")
    monkeypatch.setenv("PERMANENT_MASTER_ADMIN_USER", "dhtsolution")
    monkeypatch.setenv("PERMANENT_ADMIN_PASSWORD", "pw")
    order = []
    monkeypatch.setattr("src.main.service_identity.ensure_client",
                        lambda attempts=12, delay=10.0: order.append(("ensure", attempts)) or True)
    _orig = _FakeAsyncClient.post

    async def post(self, url, json, headers=None):
        order.append(("register", None))
        return await _orig(self, url, json, headers)

    monkeypatch.setattr(_FakeAsyncClient, "post", post)
    with TestClient(app):
        pass
    assert order == [("ensure", 1), ("register", None)]


def test_no_client_creation_without_admin_credentials_or_when_guardrail_is_off(monkeypatch):
    called = []
    monkeypatch.setattr("src.main.service_identity.ensure_client", lambda *a, **k: called.append(1) or True)
    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "true")
    with TestClient(app):  # no admin credentials
        pass
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "false")  # default is on since #526
    monkeypatch.setenv("PERMANENT_MASTER_ADMIN_USER", "dhtsolution")
    monkeypatch.setenv("PERMANENT_ADMIN_PASSWORD", "pw")
    with TestClient(app):  # guardrail disabled
        pass
    assert called == []


def test_registration_result_is_logged_on_the_guardrail_debug_logger(monkeypatch, caplog):
    """GUARDRAIL_LOG_LEVEL=DEBUG only gives the guardrail hook's logger a handler, so the
    registration outcome (HTTP status, whether a Bearer was attached) must be logged there --
    on src.main's own logger it never reaches the container log."""
    import logging

    from src.api import guardrail_hook

    monkeypatch.setenv("GUARDRAIL_URL", "http://raptor-guardrail-service:8026")
    monkeypatch.setenv("AIML_GUARDRAIL_ENABLED", "true")
    monkeypatch.setattr("src.main._guardrail_auth_headers", lambda: {"Authorization": "Bearer tok"})
    monkeypatch.setattr(guardrail_hook.logger, "propagate", True)
    with caplog.at_level(logging.DEBUG, logger=guardrail_hook.logger.name), TestClient(app):
        pass
    lines = [r.getMessage() for r in caplog.records if r.name == guardrail_hook.logger.name]
    assert any("[GB-22] registration -> HTTP 200 (Bearer attached: True)" in m for m in lines), lines
    assert not any("Bearer tok" in m for m in lines)  # never the token itself
