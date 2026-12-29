"""Swagger "Authorize" for CF-3 / GRD-X2: /docs can send the service token and the admin user token.

Before this, /docs loaded (exempt) but every "Try it out" call got 401: Swagger UI had no way to
send `Authorization` / `X-User-Authorization`. Schema-only; enforcement is tested in
test_service_auth.py and test_user_auth.py.
"""
from __future__ import annotations

import pytest
from app import main
from app.core import openapi_security as osec
from app.core.service_auth import EXEMPT_PATHS
from fastapi.testclient import TestClient

BOTH = [{"ServiceToken": [], "AdminUserToken": []}]
SERVICE_ONLY = [{"ServiceToken": []}]


@pytest.fixture(scope="module")
def schema():
    main.app.openapi_schema = None
    return main.app.openapi()


def test_security_schemes_are_declared(schema):
    schemes = schema["components"]["securitySchemes"]
    assert schemes["ServiceToken"] == {**schemes["ServiceToken"], "type": "http", "scheme": "bearer"}
    user = schemes["AdminUserToken"]
    assert (user["type"], user["in"], user["name"]) == ("apiKey", "header", "X-User-Authorization")


@pytest.mark.parametrize(("path", "method"), [
    ("/guardrail/system/disable", "post"),
    ("/guardrail/system/enable", "post"),
    ("/guardrail/system/status", "get"),
    ("/guardrail/policies", "get"),
    ("/guardrail/policies", "post"),
    ("/guardrail/policies/{policy_id}/activate", "put"),
    ("/guardrail/policies/{policy_id}", "delete"),
    ("/guardrail/{policy_id}", "put"),
])
def test_admin_operations_need_both_tokens(schema, path, method):
    assert schema["paths"][path][method]["security"] == BOTH


@pytest.mark.parametrize(("path", "method"), [
    ("/guardrail/policy/decide", "post"),
    ("/policy/check/input", "post"),
    ("/guard/check/input", "post"),
])
def test_data_plane_operations_need_only_the_service_token(schema, path, method):
    assert schema["paths"][path][method]["security"] == SERVICE_ONLY


def test_exempt_paths_declare_no_security(schema):
    for path in EXEMPT_PATHS & set(schema["paths"]):
        for op in schema["paths"][path].values():
            assert "security" not in op, path


def test_every_non_exempt_operation_declares_the_service_token(schema):
    for path, ops in schema["paths"].items():
        if path in EXEMPT_PATHS:
            continue
        for method, op in ops.items():
            assert op["security"][0].get("ServiceToken") == [], f"{method} {path}"


def test_admin_marking_matches_the_routers_mounted_with_require_guardrail_admin(schema):
    """Derived from main.ADMIN_ROUTERS (filled by the helper that mounts them with the dependency),
    so a new admin route is marked automatically."""
    mounted = [router for _, router in main.ADMIN_ROUTERS]
    assert len(mounted) == 2
    assert mounted[0] is main.guardrail_policies.router and mounted[1] is main.system.router
    admin = osec.admin_operations(main.ADMIN_ROUTERS)
    assert len(admin) >= 15
    marked = {(p, m) for p, ops in schema["paths"].items() for m, op in ops.items()
              if op.get("security") == BOTH}
    assert marked == admin


def test_docs_page_stays_open_and_persists_authorization():
    assert main.app.swagger_ui_parameters.get("persistAuthorization") is True
    r = TestClient(main.app).get("/docs")
    assert r.status_code == 200 and "persistAuthorization" in r.text


def test_description_explains_how_to_get_both_tokens(schema):
    text = schema["info"]["description"]
    assert "## Authorize" in text and "/admin/keycloak/client/token" in text and "/SSO/login" in text
