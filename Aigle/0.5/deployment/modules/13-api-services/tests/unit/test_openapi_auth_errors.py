"""BF05-25 / VIE01-450: the OpenAPI document lists 401 and 403 where the gateway can answer them."""
import os
import re
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.api.dependencies import get_current_user
from app.core.openapi_errors import (
    NO_PERMISSION_CHECK_PATH_SUFFIXES,
    PROBLEM_SCHEMA,
    add_auth_error_responses,
)
from app.core.problem import PROBLEM_MEDIA_TYPE
from app.main import app
from fastapi import HTTPException
from fastapi.testclient import TestClient

_SPEC = app.openapi()
_PROBLEM_REF = "#/components/schemas/Problem"


def _operations(secured: bool):
    for path, item in _SPEC["paths"].items():
        for method, operation in item.items():
            if bool(operation.get("security")) == secured:
                yield method, path, operation


def _checks_permission(path: str) -> bool:
    return not path.endswith(NO_PERMISSION_CHECK_PATH_SUFFIXES)


def test_every_secured_operation_lists_401_as_a_problem_document():
    secured = list(_operations(secured=True))
    assert len(secured) > 100
    missing = [f"{m.upper()} {p}" for m, p, op in secured if "401" not in op["responses"]]
    assert not missing
    for _, _, op in secured:
        assert op["responses"]["401"]["content"][PROBLEM_MEDIA_TYPE]["schema"] == {"$ref": _PROBLEM_REF}


def test_403_is_listed_exactly_where_the_permission_check_runs():
    secured = list(_operations(secured=True))
    wrong = [f"{m.upper()} {p}" for m, p, op in secured if ("403" in op["responses"]) != _checks_permission(p)]
    assert not wrong
    assert sum(_checks_permission(p) for _, p, _ in secured) == len(secured) - len(NO_PERMISSION_CHECK_PATH_SUFFIXES)


def test_public_operations_get_no_401_or_403():
    for method, path, op in _operations(secured=False):
        assert "401" not in op["responses"] and "403" not in op["responses"], f"{method.upper()} {path}"


def test_the_problem_schema_matches_what_the_gateway_sends():
    assert _SPEC["components"]["schemas"]["Problem"] == PROBLEM_SCHEMA
    body = TestClient(app).post(f"/api/{_SPEC['info']['version'].lstrip('v')}/sso/logout").json()
    assert set(PROBLEM_SCHEMA["required"]) <= set(body)


def test_the_no_permission_check_list_matches_the_routes():
    """Every secured operation calls get_current_user (and so Module 06's permission check), except
    the ones listed. Found by replacing get_current_user with a marker and calling each operation."""

    def marker():
        raise HTTPException(status_code=418)

    app.dependency_overrides[get_current_user] = marker
    try:
        client = TestClient(app, raise_server_exceptions=False)
        skips = set()
        for method, path, _ in _operations(secured=True):
            response = client.request(method.upper(), re.sub(r"\{[^}]+\}", "x", path),
                                      headers={"Authorization": "Bearer x"})
            if response.status_code != 418:
                skips.add(path)
    finally:
        app.dependency_overrides.pop(get_current_user, None)
    assert {p for p in skips if not _checks_permission(p)} == skips
    assert len(skips) == len(NO_PERMISSION_CHECK_PATH_SUFFIXES)


def test_an_operation_keeps_its_own_401_or_403():
    own = {"description": "route-specific"}
    spec = {"paths": {"/x": {"get": {"security": [{"s": []}], "responses": {"403": own}}}}}
    add_auth_error_responses(spec)
    assert spec["paths"]["/x"]["get"]["responses"]["403"] is own
    assert "401" in spec["paths"]["/x"]["get"]["responses"]


def test_adding_twice_changes_nothing():
    before = app.openapi()
    assert app.openapi() == before


@pytest.mark.parametrize("status", ["401", "403"])
def test_examples_are_valid_problem_documents(status):
    _, _, op = next(o for o in _operations(secured=True) if _checks_permission(o[1]))
    example = op["responses"][status]["content"][PROBLEM_MEDIA_TYPE]["example"]
    assert set(PROBLEM_SCHEMA["required"]) <= set(example)
    assert example["status"] == int(status)
