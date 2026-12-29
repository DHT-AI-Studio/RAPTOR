import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.keycloak.authentication import KeycloakAuthentication

router = APIRouter(tags=["System"])

bearer_scheme = HTTPBearer(auto_error=True)
_logger = logging.getLogger(__name__)


@router.get("/permission")
async def permission(
    request: Request,
    request_path: str,
    token: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    """
    檢查使用者 token 是否有存取指定路徑的權限。
    realm 一律用 settings.KEYCLOAK_REALM（這個服務唯一信任的 realm），不從 token 的 iss 解析——
    否則任何 realm 簽出的、signature 正確的 token 都能自己選要被拿去檢查哪個 realm 的權限。
    權限一律對 resource server（KEYCLOAK_CLIENT_ID，預設 raptor）檢查，
    不用 token 的 azp——raptor-mcp 等沒有權限資源的 client 簽出的 token 也能正確判斷。
    """
    user_token = token.credentials

    result = await KeycloakAuthentication.check_permission_by_uri(
        client=request.app.state.http_client,
        realm_name=settings.KEYCLOAK_REALM,
        user_token=user_token,
        resource_uri=request_path,
        # The resource server holding the API's UMA resources, not the token's azp: a token from
        # the public raptor-mcp client (MCP OAuth login) has azp=raptor-mcp, which has no
        # authorization services, and Keycloak answers that UMA request with a 500 -> 403 here.
        client_id=settings.KEYCLOAK_CLIENT_ID,
    )

    if result.status_code == 200:
        return {"message": "Permission granted"}

    try:
        body = result.json()
    except ValueError:  # not JSON
        body = None
    if isinstance(body, dict):
        detail = body.get("error_description") or body.get("error") or result.text
        error = body.get("error")
    else:  # not JSON, or JSON of another shape
        detail = result.text or f"HTTP {result.status_code}"
        error = None

    # The token or its session is no longer valid (expired, logged out, revoked): Keycloak 26
    # answers the UMA grant with 400 {"error": "invalid_grant", "error_description": "Invalid
    # bearer token"} (401 on some versions). Pass it on as 401 so the gateway can tell "log in
    # again" from "not allowed" (403 access_denied) by the status alone.
    # Keycloak itself failed: neither "log in again" nor "not allowed". 502, so the gateway
    # answers "Authentication service returned an error"; Keycloak's text is only logged.
    if result.status_code >= 500:
        _logger.warning("Keycloak UMA check failed for %s: %s %s",
                        request_path, result.status_code, (result.text or "")[:500])
        raise HTTPException(status_code=502, detail="Keycloak returned an error")
    if result.status_code == 401 or (result.status_code == 400 and error == "invalid_grant"):
        raise HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})
    raise HTTPException(status_code=403, detail=detail)
