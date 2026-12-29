import logging

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.keycloak.user import KeycloakUser

_logger = logging.getLogger(__name__)

router = APIRouter()

bearer_scheme = HTTPBearer(auto_error=True)


@router.post("/login", tags=["Public"])
def login(
    username: str = Form(...),
    password: str = Form(...),
    realm_name: str = Form("dhtsolution"),
    client_id: str = Form("raptor")
):
    """
    使用者登入，透過 Keycloak 密碼模式取得 JWT access token。
    """
    try:
        resp = KeycloakUser.user_login_secret_client(
            username=username,
            password=password,
            realm_name=realm_name,
            client_id=client_id
        )

        if resp.status_code != 200:
            error_desc = resp.json().get("error_description", resp.text)
            raise HTTPException(status_code=resp.status_code, detail=error_desc)

        # BF05-13 / VIE01-438: no cookies -- callers send the returned token as a Bearer header, and
        # nothing reads realm_name / client_id / access_token cookies any more.
        return resp.json()["access_token"]

    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 -- spans requests errors, malformed JSON, missing access_token key; surfaced to caller
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/logout", tags=["User"])
def logout(
    request: Request,
    response: Response,
    token: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    """
    使用 JWT token 登出 Keycloak。token 必須透過 Authorization: Bearer <token> 傳入，不需要 cookie。
    realm 一律用 settings.KEYCLOAK_REALM（這個服務唯一信任的 realm，VIE01-426），不從 cookie 或
    token 讀（BF05-13 / VIE01-438）。同時刪除所有 cookie。
    """
    realm_name = settings.KEYCLOAK_REALM
    try:
        resp = KeycloakUser.user_logout(token.credentials, realm_name)
    except ValueError as e:                    # /userinfo refused the token: expired, revoked or not ours
        _logger.info("logout: token refused by Keycloak: %s", e)
        raise HTTPException(status_code=401, detail="Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"}) from e
    except Exception as e:  # Keycloak admin calls (requests errors, malformed response): logged, never echoed
        _logger.exception("logout failed")
        raise HTTPException(status_code=500, detail="Logout failed") from e

    if resp.status_code != 204:
        _logger.info("logout: Keycloak answered %s: %s", resp.status_code, resp.text[:500])
        raise HTTPException(status_code=resp.status_code, detail="Logout failed")

    for cookie_name in request.cookies:
        response.delete_cookie(cookie_name)

    return {"message": "Logout successful, all cookies cleared"}
