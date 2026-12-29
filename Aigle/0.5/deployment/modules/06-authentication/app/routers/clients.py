import time
from typing import Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBasic,
    HTTPBasicCredentials,
    HTTPBearer,
)

from app.keycloak.client import (
    JwksUnavailable,
    KeycloakClient,
    ServiceTokenError,
    verify_service_token,
    verify_user_token,
)
from app.schemas.clients import ClientCreateRequest

router = APIRouter()

bearer_scheme = HTTPBearer(auto_error=True)
basic_scheme = HTTPBasic(auto_error=True)


def _keycloak_error(response) -> str:
    try:
        body = response.json()
        msg = body.get("errorMessage") or body.get("error_description") or body.get("error") or str(body)
    except ValueError:
        msg = response.text or f"HTTP {response.status_code}"
    if response.status_code == 403:
        return f"{msg} — insufficient permissions (admin token required)"
    return msg


@router.post("/client", tags=["Client"], status_code=201)
def create_client(
    body: ClientCreateRequest = Body(
        ...,
        examples=[{"client_id": "svc-example", "client_secret": "change-me-to-a-long-random-secret"}],
    ),
    realm_name: Literal["dhtsolution"] = Query("dhtsolution"),
    token: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    """建立 client：**Client authentication** 開啟、**Service account roles** 啟用。

    以 `client_id` 與 `client_secret` 建立 confidential client（不啟用 standard flow /
    direct access grants），供服務以 `client_credentials` 取得 token。`client_secret`
    不會出現在回應或日誌中。
    """
    try:
        response = KeycloakClient.create_client(
            realm_name=realm_name,
            admin_token=token.credentials,
            client_id=body.client_id,
            client_secret=body.client_secret.get_secret_value(),
        )
        if response.status_code == 201:
            location = response.headers.get("Location", "") if getattr(response, "headers", None) else ""
            return JSONResponse(
                status_code=201,
                content={
                    "message": f"Client {body.client_id} is created.",
                    "client_id": body.client_id,
                    "id": location.rstrip("/").rsplit("/", 1)[-1] or None,
                },
            )
        raise HTTPException(status_code=response.status_code, detail=_keycloak_error(response))
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 -- spans Keycloak admin calls (requests errors); surfaced to caller, secret is never in the message
        raise HTTPException(status_code=500, detail=type(e).__name__ + ": " + str(e).replace(body.client_secret.get_secret_value(), "***"))


@router.get("/client/token", tags=["Client"])
def get_client_token(
    realm_name: Literal["dhtsolution"] = Query("dhtsolution"),
    credentials: HTTPBasicCredentials = Depends(basic_scheme),
):
    """以 **Client ID / Client Secret** 取得 access token（`client_credentials`）。

    憑證以 HTTP Basic（`Authorization: Basic base64(client_id:client_secret)`）傳入，
    不放在 URL，避免 secret 出現在 access log。不需要 admin token。回應含 bearer token，
    因此帶 `Cache-Control: no-store`。
    """
    secret = credentials.password
    if not credentials.username or not secret:
        raise HTTPException(
            status_code=401,
            detail="Client ID and Client Secret are required",
            headers={"WWW-Authenticate": "Basic"},
        )
    try:
        response = KeycloakClient.get_service_token(
            realm_name=realm_name, client_id=credentials.username, client_secret=secret
        )
        if response.status_code == 200:
            body = response.json()
            return JSONResponse(
                status_code=200,
                content={
                    "access_token": body["access_token"],
                    "token_type": body.get("token_type", "Bearer"),
                    "expires_in": body.get("expires_in"),
                },
                headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
            )
        raise HTTPException(
            status_code=response.status_code,
            detail=_keycloak_error(response),
            headers={"WWW-Authenticate": "Basic"} if response.status_code == 401 else None,
        )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 -- spans Keycloak call (requests errors, malformed JSON); surfaced to caller, secret masked
        raise HTTPException(status_code=500, detail=type(e).__name__ + ": " + str(e).replace(secret, "***"))


@router.get("/client/authenticate", tags=["Client"])
def authenticate_service(
    audience: str | None = Query(None, description="若指定，token 的 aud 必須包含此值"),
    realm_name: Literal["dhtsolution"] = Query("dhtsolution"),
    token: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    """服務間驗證：檢查呼叫者出示的 **service token**（`GET /admin/keycloak/client/token` 取得）。

    把對方送來的 token 放在 `Authorization: Bearer`，回傳該 token 代表哪個 client。
    簽章以 realm 的 JWKS 驗證（僅 RS256），並檢查 `exp`、issuer，可選 `audience`。
    401：token 缺少、格式錯、過期、簽章/issuer/audience 不符；
    403：token 有效但不是 service-account token（例如一般使用者 token）；
    502：無法取得 Keycloak 的簽章金鑰。回應不含 token。
    """
    try:
        claims = verify_service_token(realm_name, token.credentials, audience)
    except ServiceTokenError as e:
        headers = {"WWW-Authenticate": "Bearer"} if e.status == 401 else None
        raise HTTPException(status_code=e.status, detail=e.reason, headers=headers)
    except JwksUnavailable:
        raise HTTPException(status_code=502, detail="Keycloak signing keys unavailable")
    aud = claims.get("aud")
    return {
        "authenticated": True,
        "client_id": claims.get("azp") or claims.get("client_id"),
        "subject": claims.get("sub"),
        "audience": aud if isinstance(aud, list) else ([aud] if aud else []),
        "roles": (claims.get("realm_access") or {}).get("roles", []),
        "expires_in": max(int(claims["exp"] - time.time()), 0),
    }


@router.get("/user/authenticate", tags=["Client"])
def authenticate_user(
    audience: str | None = Query(None, description="若指定，token 的 aud 必須包含此值"),
    realm_name: Literal["dhtsolution"] = Query("dhtsolution"),
    token: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    """使用者身分驗證（給後端服務用）：檢查一般使用者的 access token，回傳其 subject 與 realm roles。

    與 `/client/authenticate` 相同的簽章 / exp / issuer 檢查（RS256、realm JWKS），
    但身分條件相反：service-account token 回 403。後端服務（例如 module 23）用它驗證
    由 gateway 以 `X-User-Authorization` 轉送過來的使用者 token，再自行判斷角色。
    401：token 缺少、格式錯、過期、簽章/issuer/audience 不符；403：是 service-account token；
    502：無法取得 Keycloak 的簽章金鑰。回應不含 token。
    """
    try:
        claims = verify_user_token(realm_name, token.credentials, audience)
    except ServiceTokenError as e:
        headers = {"WWW-Authenticate": "Bearer"} if e.status == 401 else None
        raise HTTPException(status_code=e.status, detail=e.reason, headers=headers)
    except JwksUnavailable:
        raise HTTPException(status_code=502, detail="Keycloak signing keys unavailable")
    return {
        "authenticated": True,
        "subject": claims.get("sub"),
        "username": claims.get("preferred_username"),
        "roles": (claims.get("realm_access") or {}).get("roles", []),
        "expires_in": max(int(claims["exp"] - time.time()), 0),
    }
