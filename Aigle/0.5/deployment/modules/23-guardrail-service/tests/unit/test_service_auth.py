"""CF-3 / GRD-X2: Module 23 service-to-service authentication (ServiceAuthMiddleware).

The middleware asks raptor-keycloak-api (GET /admin/keycloak/client/authenticate) whether a
Bearer token is a valid service token. That call is replaced by an httpx.MockTransport, so
nothing touches Keycloak. The middleware is mounted on a bare FastAPI app (main.app's
lifespan needs Postgres and Redis).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import jwt
import pytest
from app import main
from app.core import service_auth
from app.core.service_auth import ServiceAuthConfigError, ServiceAuthMiddleware
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

VERIFY_URL = "http://raptor-keycloak-api:8800/admin/keycloak/client/authenticate"
TOKEN = jwt.encode({"azp": "svc-07-aiml", "iss": "http://kc/realms/dhtsolution", "aud": "x",
                    "exp": int(time.time()) + 300}, "k" * 40, algorithm="HS256", headers={"kid": "k1"})


def _settings(**over):
    base = {
        "service_auth_enabled": True,
        "service_auth_verify_url": VERIFY_URL,
        "service_auth_allowed_clients": "",
        "service_auth_cache_seconds": 30.0,
    }
    base.update(over)
    return SimpleNamespace(**base)


def _ok(client_id="svc-07-aiml", **extra):
    return httpx.Response(200, json={"authenticated": True, "client_id": client_id, "subject": "sa",
                                     "audience": [], "roles": [], "expires_in": 300, **extra})


def _client(answer=None, handler=None, **over):
    """Returns (TestClient, calls). `answer` is the verifier's response (or an exception to raise)."""
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if handler:
            return handler(request)
        if isinstance(answer, Exception):
            raise answer
        return answer if answer is not None else _ok()

    app = FastAPI()
    app.add_middleware(ServiceAuthMiddleware, settings=_settings(**over), transport=httpx.MockTransport(respond))

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        return "m"

    @app.post("/guardrail/policy/decide")
    async def decide(request: Request):
        return {"service": request.state.service_id}

    return TestClient(app), calls


def _auth(token=TOKEN):
    return {"Authorization": f"Bearer {token}"}


def _post(client, headers=None):
    return client.post("/guardrail/policy/decide", headers=headers if headers is not None else _auth())


def test_authenticated_true_reaches_protected_route():
    client, calls = _client()
    r = _post(client)
    assert r.status_code == 200
    assert r.json() == {"service": "svc-07-aiml"}
    assert len(calls) == 1
    assert str(calls[0].url).startswith(VERIFY_URL)
    assert calls[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert calls[0].url.params["realm_name"] == "dhtsolution"


def test_missing_credentials_is_401_without_calling_the_verifier():
    client, calls = _client()
    r = _post(client, headers={})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert calls == []


@pytest.mark.parametrize("header", ["Basic abc", "Bearer", "Bearer   ", "abc"])
def test_malformed_authorization_header_is_401(header):
    client, calls = _client()
    assert _post(client, headers={"Authorization": header}).status_code == 401
    assert calls == []


def test_keycloak_api_401_is_401():
    client, _ = _client(httpx.Response(401, json={"detail": "token expired"}))
    r = _post(client)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_keycloak_api_403_not_a_service_account_is_403():
    client, _ = _client(httpx.Response(403, json={"detail": "not a service-account token"}))
    assert _post(client).status_code == 403


def test_authenticated_false_is_401():
    client, _ = _client(httpx.Response(200, json={"authenticated": False, "client_id": "svc-07-aiml"}))
    assert _post(client).status_code == 401


@pytest.mark.parametrize("body", [{"client_id": "svc-07-aiml"}, {"authenticated": "true", "client_id": "x"},
                                  {"authenticated": 1, "client_id": "x"}])
def test_only_a_literal_true_counts(body):
    client, _ = _client(httpx.Response(200, json=body))
    assert _post(client).status_code == 401


def test_authenticated_true_without_client_id_is_401():
    client, _ = _client(httpx.Response(200, json={"authenticated": True}))
    assert _post(client).status_code == 401


def test_non_json_or_non_object_body_fails_closed_503():
    for resp in (httpx.Response(200, text="<html>"), httpx.Response(200, json=["authenticated"])):
        client, _ = _client(resp)
        assert _post(client).status_code == 503


@pytest.mark.parametrize("status", [500, 502, 503, 404])
def test_verifier_errors_fail_closed_503(status):
    client, _ = _client(httpx.Response(status, json={"detail": "boom"}))
    assert _post(client).status_code == 503


def test_unreachable_or_timeout_fails_closed_503():
    for exc in (httpx.ConnectError("refused"), httpx.ReadTimeout("slow")):
        client, _ = _client(exc)
        assert _post(client).status_code == 503


def test_allowlist_miss_is_403_and_hit_is_200():
    client, _ = _client(_ok("svc-other"), service_auth_allowed_clients="svc-07-aiml, svc-12-docproc")
    assert _post(client).status_code == 403
    client, _ = _client(_ok("svc-12-docproc"), service_auth_allowed_clients="svc-07-aiml, svc-12-docproc")
    assert _post(client).status_code == 200


def test_empty_allowlist_accepts_any_authenticated_service():
    client, _ = _client(_ok("svc-anything"))
    assert _post(client).json() == {"service": "svc-anything"}


def test_health_and_metrics_need_no_credentials_and_no_verifier_call():
    client, calls = _client(httpx.Response(500))
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert calls == []
    # exact match only: a look-alike path is still protected
    assert client.get("/health/x").status_code == 401


def test_positive_answers_are_cached_then_expire():
    client, calls = _client(service_auth_cache_seconds=0.2)
    assert _post(client).status_code == 200
    assert _post(client).status_code == 200
    assert len(calls) == 1
    time.sleep(0.3)
    assert _post(client).status_code == 200
    assert len(calls) == 2


def test_cache_is_bounded_by_token_lifetime_and_disabled_at_zero():
    client, calls = _client(_ok(expires_in=0))
    _post(client)
    _post(client)
    assert len(calls) == 2  # expires_in=0 -> never cached
    client, calls = _client(service_auth_cache_seconds=0)
    _post(client)
    _post(client)
    assert len(calls) == 2


def test_negative_answers_are_not_cached():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        return httpx.Response(401, json={"detail": "x"}) if state["n"] == 1 else _ok()

    client, calls = _client(handler=handler)
    assert _post(client).status_code == 401
    assert _post(client).status_code == 200
    assert len(calls) == 2


def test_different_tokens_are_not_confused_by_the_cache():
    def handler(request):
        return _ok("svc-a") if request.headers["authorization"].endswith("aaa") else httpx.Response(401, json={})

    client, _ = _client(handler=handler)
    assert _post(client, _auth("aaa")).status_code == 200
    assert _post(client, _auth("bbb")).status_code == 401


def test_disabled_flag_is_a_pass_through():
    calls = []
    app = FastAPI()
    app.add_middleware(ServiceAuthMiddleware, settings=_settings(service_auth_enabled=False),
                       transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(500)))

    @app.post("/guardrail/policy/decide")
    async def decide():
        return {"ok": True}

    assert TestClient(app).post("/guardrail/policy/decide").status_code == 200
    assert calls == []


def test_enabled_without_verify_url_refuses_to_start():
    with pytest.raises(ServiceAuthConfigError, match="SERVICE_AUTH_VERIFY_URL"):
        ServiceAuthMiddleware(FastAPI(), _settings(service_auth_verify_url="  "))


def test_tokens_are_not_logged(caplog):
    client, _ = _client()
    with caplog.at_level("DEBUG"):
        _post(client)
        _post(client, _auth("garbage"))
    assert TOKEN not in caplog.text
    assert "garbage" not in caplog.text


def test_allowlist_parsing():
    assert service_auth.parse_allowlist(" a , b,,") == frozenset({"a", "b"})
    assert service_auth.parse_allowlist("") == frozenset()


def test_real_routers_are_all_protected_and_health_stays_open(monkeypatch):
    """Mount main's real routers behind the middleware: every route but the exempt ones needs a credential."""
    monkeypatch.setattr(main, "_missing_guard_models", lambda *a, **k: _async([]))
    app = FastAPI()
    app.router.routes.extend(main.app.routes)
    app.add_middleware(ServiceAuthMiddleware, settings=_settings(),
                       transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    client = TestClient(app, raise_server_exceptions=False)

    checked = 0
    for path, methods in main.app.openapi()["paths"].items():
        if path in service_auth.EXEMPT_PATHS:
            continue
        concrete = path.replace("{", "").replace("}", "") or "/"
        for method in methods:
            assert client.request(method.upper(), concrete).status_code == 401, f"{method} {path} is unprotected"
            checked += 1
    assert checked > 30
    assert client.get("/health").status_code not in (401, 403)  # exempt; may be 503 without Redis/Ollama


async def _async(value):
    return value


# --- DEBUG diagnostics: say *why* a 401/403/503 happened, never log the credential ---

def _debug(caplog, token=TOKEN, **client_kwargs):
    client, _ = _client(**client_kwargs)
    with caplog.at_level("DEBUG", logger="app.core.service_auth"):
        client.post("/guardrail/policy/decide", headers=_auth(token) if token else {})
    return caplog.text


def test_debug_log_says_no_authorization_header(caplog):
    text = _debug(caplog, token=None)
    assert "Authorization header absent" in text
    assert "missing credentials" in text


def test_debug_log_shows_keycloak_api_rejection_with_unverified_claims(caplog):
    text = _debug(caplog, answer=httpx.Response(401, json={"detail": "issuer mismatch"}))
    assert "keycloak-api said 401" in text
    assert "issuer mismatch" in text
    assert "azp='svc-07-aiml'" in text
    assert TOKEN not in text


def test_debug_log_shows_unreachable_verifier(caplog):
    text = _debug(caplog, answer=httpx.ConnectError("refused"))
    assert "verifier unreachable" in text
    assert "ConnectError" in text


def test_debug_log_shows_allowlist_miss(caplog):
    text = _debug(caplog, answer=_ok("svc-other"), service_auth_allowed_clients="svc-07-aiml")
    assert "svc-other" in text and "not in the allowlist" in text


def test_debug_log_shows_accept_and_cache_hit(caplog):
    client, _ = _client()
    with caplog.at_level("DEBUG", logger="app.core.service_auth"):
        _post(client)
        _post(client)
    assert "accepted /guardrail/policy/decide as service=svc-07-aiml" in caplog.text
    assert "accepted from cache" in caplog.text


def test_startup_logs_effective_config_without_secrets(caplog):
    client, _ = _client(service_auth_allowed_clients="svc-07-aiml")
    with caplog.at_level("INFO", logger="app.core.service_auth"):
        client.get("/health")  # Starlette builds the middleware on the first request
    assert f"verify_url={VERIFY_URL}" in caplog.text
    assert "svc-07-aiml" in caplog.text


def test_describe_states_enabled_config_and_disabled():
    """lifespan logs this once after logging is configured (the middleware's own __init__ line is
    emitted before any handler exists, so it never reached the container log)."""
    on = service_auth.describe(_settings(service_auth_allowed_clients="svc-07-aiml, svc-13-api-gateway"))
    assert on == (f"[service-auth] enabled: verify_url={VERIFY_URL} "
                  "allowed_clients=['svc-07-aiml', 'svc-13-api-gateway'] cache=30.0s")
    assert service_auth.describe(_settings(service_auth_allowed_clients="")).endswith(
        "allowed_clients=any authenticated service cache=30.0s")
    assert service_auth.describe(_settings(service_auth_enabled=False)).startswith("[service-auth] disabled")
