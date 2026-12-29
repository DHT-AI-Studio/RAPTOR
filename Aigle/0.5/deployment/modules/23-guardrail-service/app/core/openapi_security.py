"""Swagger "Authorize" support for Module 23's CF-3 / GRD-X2 authentication.

`/docs` itself stays open (it is in service_auth.EXEMPT_PATHS), but with SERVICE_AUTH_ENABLED=true
every "Try it out" call needs credentials Swagger UI cannot send on its own, so it got 401. This
declares them as OpenAPI security schemes, which adds the Authorize button and makes Swagger attach:

  * ServiceToken   -> `Authorization: Bearer <service token>` on every protected operation;
  * AdminUserToken -> `X-User-Authorization: Bearer <user JWT>` on the admin operations, i.e. the
    routers app/main.py mounts with `require_guardrail_admin` (its ADMIN_ROUTERS, recorded by the
    same helper that mounts them, so the two cannot drift).

Schema only: enforcement is unchanged (ServiceAuthMiddleware + require_guardrail_admin).
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute

from app.core.service_auth import EXEMPT_PATHS

SERVICE_SCHEME = "ServiceToken"
USER_SCHEME = "AdminUserToken"

SECURITY_SCHEMES: dict[str, Any] = {
    SERVICE_SCHEME: {
        "type": "http",
        "scheme": "bearer",
        "description": "Service token of the calling workload, sent as `Authorization: Bearer <token>`. "
                       "Get one from raptor-keycloak-api `GET /admin/keycloak/client/token` (HTTP Basic "
                       "client_id:secret). Paste the token only; Swagger adds `Bearer `.",
    },
    USER_SCHEME: {
        "type": "apiKey",
        "in": "header",
        "name": "X-User-Authorization",
        "description": "Admin routes only: the end user's JWT (realm role `guardrail-admin`, e.g. "
                       "`dht_developer`) from raptor-keycloak-api `POST /SSO/login`. Paste it WITH the "
                       "prefix: `Bearer <access_token>`.",
    },
}

DOCS_AUTH_HELP = (
    "\n\n## Authorize (testing from /docs)\n\n"
    "With `SERVICE_AUTH_ENABLED=true`, \"Try it out\" returns **401** until you click **Authorize**:\n\n"
    "1. **ServiceToken** (every route): an `svc-13-api-gateway` service token. The gateway's secret is "
    "on its volume: `docker exec raptor-api-gateway-<version> cat /app/service-auth/client-secret`, then "
    "`curl -u svc-13-api-gateway:<secret> http://<host>:8800/admin/keycloak/client/token` and paste "
    "`access_token` (without `Bearer`).\n"
    "2. **AdminUserToken** (only `/guardrail/policies*`, `/guardrail/{policy_id}`, `/guardrail/system/*`): "
    "log in as a user holding `guardrail-admin` (`dht_developer` has it) with "
    "`curl -X POST -F username=dht_developer -F password=<password> http://<host>:8800/SSO/login` and "
    "paste `Bearer <access_token>`.\n\n"
    "Admin routes also require the service to be in `ADMIN_ALLOWED_CLIENTS` (default "
    "`svc-13-api-gateway`). Tokens are kept across page reloads in this browser only."
)


def admin_operations(admin_routers: Iterable[tuple[str, APIRouter]]) -> set[tuple[str, str]]:
    """(full path, lower-case method) of every operation on the given (prefix, router) pairs.

    Reads the routers' own APIRoutes rather than app.routes: newer FastAPI keeps included
    routers as lazy internal objects there, so walking app.routes would miss them."""
    ops: set[tuple[str, str]] = set()
    for prefix, router in admin_routers:
        for route in router.routes:
            if isinstance(route, APIRoute) and route.include_in_schema:
                ops.update((prefix + route.path_format, method.lower()) for method in route.methods)
    return ops


def install(app: FastAPI, admin_routers: Iterable[tuple[str, APIRouter]]) -> None:
    """Wrap app.openapi so the generated schema declares the security schemes."""
    base = app.openapi
    admin_routers = list(admin_routers)  # main.py appends to its list before the schema is built

    def openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = base()
        schema.setdefault("components", {}).setdefault("securitySchemes", {}).update(SECURITY_SCHEMES)
        admin = admin_operations(admin_routers)
        for path, operations in schema.get("paths", {}).items():
            if path in EXEMPT_PATHS:
                continue
            for method, operation in operations.items():
                if not isinstance(operation, dict):
                    continue
                requirement = {SERVICE_SCHEME: []}
                if (path, method) in admin:
                    requirement[USER_SCHEME] = []
                operation["security"] = [requirement]
        app.openapi_schema = schema
        return schema

    app.openapi = openapi  # type: ignore[method-assign]
