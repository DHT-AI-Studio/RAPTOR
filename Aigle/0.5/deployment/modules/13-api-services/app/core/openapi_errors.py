"""BF05-25 / VIE01-450: list 401 and 403 on the operations that can answer them.

Authentication happens in dependencies (``get_current_user``, or ``verify_jwt`` for logout), which
FastAPI cannot attach responses to, so the generated document listed no 401 or 403 anywhere. This
adds them after the document is built:

- 401 on every operation that declares the bearer security scheme: a missing, invalid or expired
  token, or a session that has ended.
- 403 on those that also go through Module 06's permission check (``get_current_user``), which is
  every secured operation except logout. Role checks (gdpr-admin, model-admin, ...) answer 403 too.

Both are the gateway's problem document (``app/core/problem.py``). An operation that already lists
the status keeps its own entry. Nothing here changes how a request is handled.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI

from app.core.problem import PROBLEM_MEDIA_TYPE

PROBLEM_SCHEMA_NAME = "Problem"
PROBLEM_SCHEMA: dict[str, Any] = {
    "title": "Problem",
    "type": "object",
    "description": "The gateway's error document (RFC 9457). Errors may carry extra members, "
                   "such as `errors` on a 422 or `policy_id` on a policy violation.",
    "required": ["type", "title", "status", "detail", "request_id"],
    "properties": {
        "type": {"type": "string", "description": "`about:blank`, or `urn:raptor:error:<code>` when the error "
                                                  "has a machine-readable code"},
        "title": {"type": "string", "description": "The HTTP status phrase"},
        "status": {"type": "integer"},
        "detail": {"type": "string", "description": "A short sentence for the caller"},
        "request_id": {"type": "string", "description": "The request's X-Request-ID, the key to the gateway's logs"},
    },
    "additionalProperties": True,
}

# Secured operations that only verify the token and skip Module 06's permission check, so they
# never answer 403. tests/unit/test_openapi_auth_errors.py checks this list against the routes.
NO_PERMISSION_CHECK_PATH_SUFFIXES = ("/sso/logout",)

_REF = {"$ref": f"#/components/schemas/{PROBLEM_SCHEMA_NAME}"}


def _response(description: str, title: str, status: int, detail: str) -> dict[str, Any]:
    example = {"type": "about:blank", "title": title, "status": status, "detail": detail,
               "request_id": "3f1c2b9e-8d7a-4c55-9b0e-2a6f1d4e7c10"}
    return {"description": description, "content": {PROBLEM_MEDIA_TYPE: {"schema": _REF, "example": example}}}


UNAUTHORIZED = _response(
    "Not authenticated: the bearer token is missing, invalid or expired, or its session has ended. "
    "The response carries `WWW-Authenticate: Bearer`.",
    "Unauthorized", 401, "Token expired",
)
FORBIDDEN = _response(
    "Authenticated, but not allowed: the account has no permission for this resource, or lacks a "
    "role the operation requires.",
    "Forbidden", 403, "You do not have permission to access this resource",
)

_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


def add_auth_error_responses(spec: dict[str, Any]) -> dict[str, Any]:
    """Add the 401/403 responses (and the Problem schema) to a generated OpenAPI document."""
    touched = False
    for path, item in spec.get("paths", {}).items():
        checks_permission = not path.endswith(NO_PERMISSION_CHECK_PATH_SUFFIXES)
        for method in _METHODS:
            operation = item.get(method)
            if not operation or not operation.get("security"):
                continue
            responses = operation.setdefault("responses", {})
            responses.setdefault("401", UNAUTHORIZED)
            if checks_permission:
                responses.setdefault("403", FORBIDDEN)
            touched = True
    if touched:
        spec.setdefault("components", {}).setdefault("schemas", {}).setdefault(PROBLEM_SCHEMA_NAME, PROBLEM_SCHEMA)
    return spec


def install_auth_error_responses(app: FastAPI) -> None:
    """Make ``app.openapi()`` return the document with the 401/403 responses added."""
    build: Callable[[], dict[str, Any]] = app.openapi

    def openapi() -> dict[str, Any]:
        return add_auth_error_responses(build())

    app.openapi = openapi  # type: ignore[method-assign]
