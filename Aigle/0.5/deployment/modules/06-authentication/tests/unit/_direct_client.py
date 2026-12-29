"""Call app/routers/clients.py's route functions directly, without a TestClient.

A TestClient needs httpx, which is not in this module's requirements.txt, and CI
installs only that plus pytest (same reason as test_gdpr_new_user_webhook.py).
Credentials still go through the routes' real HTTPBasic / HTTPBearer scheme
objects (on a hand-built Starlette Request), so missing or malformed
Authorization headers fail exactly as they would in FastAPI.
"""
import asyncio
import json

from app.routers import clients
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.requests import Request


class Response:
    def __init__(self, status_code, body, headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.text = json.dumps(body)

    def json(self):
        return self._body


def _credentials(scheme, headers):
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    request = Request({"type": "http", "method": "GET", "path": "/", "query_string": b"", "headers": raw})
    return asyncio.run(scheme(request))


def _token_route(headers, params):
    creds = _credentials(clients.basic_scheme, headers)
    return clients.get_client_token(realm_name="dhtsolution", credentials=creds)


def _authenticate_route(headers, params):
    creds = _credentials(clients.bearer_scheme, headers)
    return clients.authenticate_service(audience=params.get("audience"), realm_name="dhtsolution", token=creds)


def _user_authenticate_route(headers, params):
    creds = _credentials(clients.bearer_scheme, headers)
    return clients.authenticate_user(audience=params.get("audience"), realm_name="dhtsolution", token=creds)


_ROUTES = {
    "/admin/keycloak/client/token": _token_route,
    "/admin/keycloak/client/authenticate": _authenticate_route,
    "/admin/keycloak/user/authenticate": _user_authenticate_route,
}


class DirectClient:
    """The small subset of TestClient these tests use: get(url, headers=, params=)."""

    def get(self, url, headers=None, params=None):
        try:
            result = _ROUTES[url](headers or {}, params or {})
        except HTTPException as e:
            return Response(e.status_code, {"detail": e.detail}, e.headers)
        if isinstance(result, JSONResponse):
            return Response(result.status_code, json.loads(result.body), dict(result.headers))
        return Response(200, result)
