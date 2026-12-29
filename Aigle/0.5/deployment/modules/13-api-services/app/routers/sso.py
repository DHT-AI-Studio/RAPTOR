import logging
import uuid

import httpx
from fastapi import (
    APIRouter,
    Depends,
    Form,
    HTTPException,
    Request,
    Response,
)
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.rate_limiter import check_login_failures, record_login_failure
from app.core.security import verify_jwt

_logger = logging.getLogger(__name__)

router = APIRouter()

# OAuth2 Password Flow for Swagger UI - points to SSO login endpoint
bearer_scheme = OAuth2PasswordBearer(tokenUrl=f"/api/{get_settings().api_version}/sso/login", auto_error=True)

# ==============================
# Downstream Auth Service
# ==============================

TIMEOUT = 60


# ==============================
# LOGIN (Proxy)
# ==============================
# BF05-3 / VIE01-428: the realm and client come from settings, never from the caller (extra form
# fields such as realm_name/client_id are ignored, so older callers that still send them keep
# working). Every failed sign-in gets the same 401 -- what Module 06/Keycloak actually said is
# logged here against the request's X-Request-ID only, so callers can't tell a wrong password from
# an unknown user, realm or client. Failed attempts are limited per client IP and per username.
INVALID_CREDENTIALS = HTTPException(
    status_code=401,
    detail="Invalid credentials",
    headers={"WWW-Authenticate": "Bearer"},
)
AUTH_UNAVAILABLE = HTTPException(status_code=503, detail="Authentication service unavailable")


# BF05-25 / VIE01-450: what login and logout answer, for the OpenAPI document only (attached with
# `responses=`, so the replies themselves are neither validated nor filtered).
class LoginResponse(BaseModel):
    access_token: str = Field(..., description="JWT access token; send it as `Authorization: Bearer <token>`")
    token_type: str = Field(..., description="Always `bearer`", examples=["bearer"])


class LogoutResponse(BaseModel):
    message: str = Field(..., examples=["Logout successful, all cookies cleared"])


def _request_id(request: Request) -> str:
    return (request.headers.get("X-Request-ID")
            or getattr(request.state, "correlation_id", None)
            or str(uuid.uuid4()))


async def _post_login(url: str, data: dict[str, str]) -> httpx.Response:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        return await client.post(url, data=data)


@router.post(
    "/login",
    tags=["Single Sign-On"],
    summary="Login",
    description="Obtain a JWT access token; send it as `Authorization: Bearer <token>` on every API call (no cookies are set). "
                "A failed sign-in always returns 401 `Invalid credentials`; too many failed attempts from one "
                "IP or for one username return 429 with `Retry-After`.",
    responses={200: {"model": LoginResponse, "description": "Signed in"}},
)
async def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    settings = get_settings()
    auth_url = f"{settings.auth_service_url}/SSO/login"
    realm_name = settings.keycloak_realm
    client_id = settings.keycloak_client_id
    request_id = _request_id(request)
    client_ip = request.client.host if request.client else "unknown"
    redis = getattr(request.app.state, "redis_client", None)

    if redis is not None:
        await check_login_failures(
            redis, client_ip, username,
            settings.sso_login_ip_failures_per_minute, settings.sso_login_username_failures_per_minute,
        )

    try:
        resp = await _post_login(auth_url, {
            "username": username,
            "password": password,
            "realm_name": realm_name,
            "client_id": client_id,
        })
    except httpx.RequestError as e:
        _logger.error("[sso] login: auth service unreachable: request_id=%s error=%r", request_id, e)
        raise AUTH_UNAVAILABLE from e

    if resp.status_code >= 500:
        _logger.error("[sso] login: auth service error: request_id=%s status=%s body=%s",
                      request_id, resp.status_code, resp.text[:1000])
        raise AUTH_UNAVAILABLE
    if resp.status_code != 200:
        _logger.info("[sso] login failed: request_id=%s status=%s body=%s",
                     request_id, resp.status_code, resp.text[:1000])
        if redis is not None:
            await record_login_failure(redis, client_ip, username)
        raise INVALID_CREDENTIALS

    # 取得 token，統一成 OAuth2 標準格式讓 Swagger UI 能正確提取
    try:
        raw = resp.json()
    except ValueError as e:
        _logger.error("[sso] login: auth service sent a non-JSON token: request_id=%s", request_id)
        raise AUTH_UNAVAILABLE from e
    if isinstance(raw, str):
        token_response = {"access_token": raw, "token_type": "bearer"}
    elif isinstance(raw, dict) and "access_token" in raw:
        token_response = raw
    else:
        _logger.error("[sso] login: auth service sent no access_token: request_id=%s", request_id)
        raise AUTH_UNAVAILABLE

    # BF05-13 / VIE01-438: no cookies. Every API call authenticates with the Authorization header and
    # nothing ever read the realm_name / client_id / access_token cookies login used to set (logout,
    # the last reader, now takes the realm from the verified token) -- so none are set, and a browser
    # has no ambient credential to send cross-site.
    return token_response


# ==============================
# LOGOUT (Proxy)
# ==============================
async def _post_logout(url: str, token: str) -> httpx.Response:
    # Module 06 takes the realm from its own settings (BF05-13 / VIE01-438): the bearer token is all it needs.
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        return await client.post(url, headers={"Authorization": f"Bearer {token}"})


@router.post(
    "/logout",
    tags=["Single Sign-On"],
    summary="Logout",
    description="Invalidate the current token. Requires the `Authorization: Bearer <token>` header only -- no "
                "cookie. Cookies left by older versions are cleared.",
    responses={200: {"model": LogoutResponse, "description": "Signed out; the token no longer works"}},
)
async def logout(
    request: Request,
    response: Response,
    token: str = Depends(bearer_scheme),
):
    """
    Proxy logout to Auth Service.

    BF05-13 / VIE01-438: works with the bearer header alone. The token is verified first (signature,
    issuer, audience, expiry -- verify_jwt), and the realm is the one that verification pinned the
    issuer to (settings.keycloak_realm, VIE01-426), never a cookie the caller sends; Module 06 uses
    that same configured realm.
    """
    settings = get_settings()
    auth_url = f"{settings.auth_service_url}/SSO/logout"
    await verify_jwt(request, settings)

    try:
        resp = await _post_logout(auth_url, token)

        # Module 06's reply is logged against the request ID only, never echoed (same as login).
        if resp.status_code not in (200, 204):
            request_id = _request_id(request)
            _logger.info("[sso] logout failed: request_id=%s status=%s body=%s",
                         request_id, resp.status_code, resp.text[:1000])
            if resp.status_code >= 500:
                raise AUTH_UNAVAILABLE
            raise HTTPException(status_code=resp.status_code, detail="Logout failed")

        # 刪除舊版 login 留下的 cookie（現在的 login 不再設 cookie）
        for cookie_name in request.cookies:
            response.delete_cookie(cookie_name)

        return {"message": "Logout successful, all cookies cleared"}

    except httpx.RequestError as e:
        _logger.error("[sso] logout: auth service unreachable: request_id=%s error=%r", _request_id(request), e)
        raise AUTH_UNAVAILABLE from e
    except HTTPException:
        raise
    except Exception as e:  # last-resort net: logged with the request ID, never echoed to the caller
        _logger.exception("[sso] logout failed: request_id=%s", _request_id(request))
        raise HTTPException(status_code=500, detail="Logout failed") from e
