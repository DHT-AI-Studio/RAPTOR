"""HTTP + WebSocket proxy for Module 34 (real-time audio), mounted at /api/{api_version}/audio.

RA-7 / VIE01-300: lets voice clients reach Module 34 entirely through the gateway's standard
ingress (including Module 06's optional TLS proxy on :8013, which already forwards
Upgrade/Connection headers to this gateway):

    POST /api/{v}/audio/session/token  (Bearer JWT)
        -> POST http://raptor-realtime-audio:8034/audio/session/token

    ws://gateway:8012/api/{v}/audio/stream?token={ws_ticket}[&session_id={id}]
        -> ws://raptor-realtime-audio:8034/audio/stream?token={ws_ticket}[&session_id={id}]

Security & lifecycle guarantees:
- Ticket issuance (`POST /session/token`) runs through the gateway's normal HTTP stack:
  `get_current_user` (JWT + Module 06 UMA + per-user rate limit), `ProcessingRestrictionMiddleware`
  (blocks GDPR-restricted users with 451 before any ticket is issued), and `RequestLoggingMiddleware`
  (access log / Grafana visibility).
- Pre-Upgrade ticket check: Module 13 checks `rt:ws_ticket:{token}` in the shared Redis before
  completing the WebSocket Upgrade handshake. Missing/expired/invalid ticket -> HTTP 401;
  Redis outage -> HTTP 503 (fail closed). The ticket is NEVER consumed here — Module 34
  atomically consumes it (`GETDEL`) after its own concurrency/per-user quota check.
- Upstream connects before `websocket.accept()`: if Module 34 denies the Upgrade (e.g. 401 on a
  raced ticket or 503 when `RT_MAX_SESSIONS` / `RT_MAX_SESSIONS_PER_USER` is full), the HTTP
  status is returned to the client without upgrading and without burning the ticket.
- Transparent, unbuffered bidirectional forwarding of both binary audio frames and text JSON
  control frames (`compression=None` to avoid permessage-deflate buffering latency; upstream
  WebSocket keepalive pings enabled so idle links stay alive through intermediate proxies).
- Sets `X-Real-IP` (matching `app.core.client_ip`: last `X-Forwarded-For` value, else peer IP —
  never trusting a client-supplied `X-Real-IP`) and `X-Forwarded-For` on the upstream handshake.
- Clean close propagation in either direction, preserving RFC 6455 close codes/reasons.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from http import HTTPStatus
from typing import Annotated, Any

import httpx
import websockets
import websockets.exceptions as ws_exc
from fastapi import APIRouter, Depends, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.websockets import WebSocketState

from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.core.problem import (
    PROBLEM_MEDIA_TYPE,
    proxy_json_response,
    upstream_unreachable,
)
from app.core.problem import (
    request_id as get_request_id,
)

router = APIRouter(tags=["Audio"])
_logger = logging.getLogger(__name__)

TICKET_PREFIX = "rt:ws_ticket:"

# RFC 6455 §7.4.1 codes valid to transmit in a Close frame (1004/1005/1006/1015 are reserved).
_STANDARD_WIRE_CLOSE_CODES = frozenset({
    1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014,
})
_MAX_CLOSE_REASON_BYTES = 123
_UPSTREAM_PING_INTERVAL_S = 20.0
_UPSTREAM_PING_TIMEOUT_S = 20.0


class AudioSessionTokenResponse(BaseModel):
    """One-time WebSocket ticket issued by Module 34 for `/audio/stream`."""

    token: str
    expires_in: int


def _wire_close_code(code: int | None, default: int = 1000) -> int:
    if isinstance(code, int) and (code in _STANDARD_WIRE_CLOSE_CODES or 3000 <= code <= 4999):
        return code
    return default


def _truncate_reason(reason: str | None) -> str:
    if not reason:
        return ""
    encoded = reason.encode("utf-8")
    if len(encoded) <= _MAX_CLOSE_REASON_BYTES:
        return reason
    return encoded[:_MAX_CLOSE_REASON_BYTES].decode("utf-8", errors="ignore")


def _upstream_http_url(base_url: str, path: str) -> str:
    url = base_url.rstrip("/")
    if url.startswith("ws://"):
        url = "http://" + url[len("ws://"):]
    elif url.startswith("wss://"):
        url = "https://" + url[len("wss://"):]
    return f"{url}{path}"


def _upstream_ws_url(base_url: str, query: str) -> str:
    url = base_url.rstrip("/")
    if url.startswith("http://"):
        url = "ws://" + url[len("http://"):]
    elif url.startswith("https://"):
        url = "wss://" + url[len("https://"):]
    target = f"{url}/audio/stream"
    return f"{target}?{query}" if query else target


def _proxy_headers(websocket: WebSocket) -> dict[str, str]:
    """Build forwarding headers for the upstream WebSocket handshake.

    Derives `X-Real-IP` the same way `app.core.client_ip.client_ip()` does (last
    `X-Forwarded-For` value from the nearest proxy, else the peer IP), never trusting
    a client-supplied `X-Real-IP`.
    """
    peer_ip = websocket.client.host if websocket.client else ""
    existing_xff = [
        part.strip()
        for line in websocket.headers.getlist("x-forwarded-for")
        for part in line.split(",")
        if part.strip()
    ]
    xff_parts = [*existing_xff, *([peer_ip] if peer_ip else [])]
    real_ip = existing_xff[-1] if existing_xff else peer_ip

    headers: dict[str, str] = {}
    if real_ip:
        headers["X-Real-IP"] = real_ip
    if xff_parts:
        headers["X-Forwarded-For"] = ", ".join(xff_parts)
    if request_id := websocket.headers.get("x-request-id"):
        headers["X-Request-ID"] = request_id
    return headers


def _requested_subprotocols(websocket: WebSocket) -> list[str]:
    return [
        proto.strip()
        for line in websocket.headers.getlist("sec-websocket-protocol")
        for proto in line.split(",")
        if proto.strip()
    ]


@router.post(
    "/session/token",
    summary="Issue a one-time WebSocket ticket for real-time audio streaming",
    response_model=AudioSessionTokenResponse,
)
async def issue_audio_session_token(
    request: Request,
    _current_user: Annotated[dict[str, Any], Depends(get_current_user)],
):
    """Proxy `POST /audio/session/token` to Module 34 using the caller's verified Bearer JWT.

    Running ticket issuance through the gateway ensures JWT + UMA authorization, GDPR
    processing-restriction enforcement (451), per-user rate limiting, and access-log visibility
    even for deployments where Module 34 is private behind the gateway.
    """
    settings = get_settings()
    url = _upstream_http_url(settings.realtime_audio_url, "/audio/session/token")
    headers: dict[str, str] = {"X-Request-ID": get_request_id(request)}
    if auth := request.headers.get("authorization"):
        headers["Authorization"] = auth

    shared = getattr(request.app.state, "http_client", None)
    try:
        if shared is not None:
            response = await shared.post(url, headers=headers, timeout=settings.request_timeout)
        else:
            async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
                response = await client.post(url, headers=headers)
    except httpx.RequestError as exc:
        return upstream_unreachable(request, exc)

    return proxy_json_response(request, response)


async def _deny(websocket: WebSocket, status_code: int, code: str, detail: str) -> None:
    """Reject the WebSocket Upgrade with a real HTTP status via ASGI denial-response extension."""
    try:
        title = HTTPStatus(status_code).phrase
    except ValueError:
        title = "Error"
    body = {
        "type": f"urn:raptor:error:{code}",
        "title": title,
        "status": status_code,
        "detail": detail,
        "error": code,
    }
    response = JSONResponse(status_code=status_code, content=body, media_type=PROBLEM_MEDIA_TYPE)
    # uvicorn's websockets implementation adds its own Content-Length / Content-Type to denial
    # responses; sending ours too produces duplicate Content-Length headers that strict clients
    # (including Python websockets) reject as an invalid HTTP response.
    response.raw_headers = [
        (k, v) for k, v in response.raw_headers if k not in (b"content-length", b"content-type")
    ]
    try:
        await websocket.send_denial_response(response)
    except RuntimeError:
        await websocket.close(code=1008)


def _upstream_denial_status(exc: Exception) -> tuple[int, str, str]:
    response = getattr(exc, "response", None)
    raw_status = getattr(response, "status_code", None)
    if raw_status is None:
        raw_status = getattr(exc, "status_code", 502)
    if raw_status == 401:
        return 401, "invalid_ticket", "WebSocket ticket is missing, expired, or already used"
    if raw_status == 503:
        return 503, "upstream_unavailable", "Real-time audio service rejected the connection (capacity or unavailable)"
    if raw_status == 504:
        return 504, "upstream_timeout", "Real-time audio service did not respond in time"
    if 400 <= raw_status < 500:
        return raw_status, "upstream_rejected", "Real-time audio service rejected the WebSocket upgrade"
    return 502, "upstream_error", "Real-time audio service returned an error during handshake"


async def _validate_ticket(websocket: WebSocket, token: str | None) -> bool:
    """Verify `rt:ws_ticket:{token}` exists in Redis without consuming it."""
    if not token or not token.strip():
        await _deny(websocket, 401, "invalid_ticket", "Missing WebSocket ticket")
        return False
    redis = getattr(websocket.app.state, "redis_client", None)
    if redis is None:
        _logger.warning("Audio WS proxy rejected: redis_client is not initialised")
        await _deny(websocket, 503, "redis_unavailable", "Ticket validation store is unavailable")
        return False
    try:
        exists = await redis.exists(f"{TICKET_PREFIX}{token}")
    except Exception as exc:  # noqa: BLE001 — fail closed on any Redis outage
        _logger.warning("Audio WS ticket lookup failed in Redis: %s", exc)
        await _deny(websocket, 503, "redis_unavailable", "Ticket validation store is unavailable")
        return False
    if not exists:
        await _deny(websocket, 401, "invalid_ticket", "WebSocket ticket is missing, expired, or already used")
        return False
    return True


async def _client_to_upstream(websocket: WebSocket, upstream: Any) -> tuple[str, int, str]:
    try:
        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                return (
                    "client",
                    _wire_close_code(message.get("code"), 1000),
                    _truncate_reason(message.get("reason")),
                )
            if message.get("bytes") is not None:
                await upstream.send(message["bytes"])
            elif message.get("text") is not None:
                await upstream.send(message["text"])
    except WebSocketDisconnect as exc:
        return "client", _wire_close_code(exc.code, 1000), _truncate_reason(getattr(exc, "reason", ""))
    except ws_exc.ConnectionClosed:
        return (
            "upstream",
            _wire_close_code(getattr(upstream, "close_code", None), 1000),
            _truncate_reason(getattr(upstream, "close_reason", "")),
        )


async def _upstream_to_client(websocket: WebSocket, upstream: Any) -> tuple[str, int, str]:
    try:
        async for payload in upstream:
            if isinstance(payload, bytes):
                await websocket.send_bytes(payload)
            else:
                await websocket.send_text(payload)
    except ws_exc.ConnectionClosed:
        pass
    except (WebSocketDisconnect, RuntimeError):
        return "client", 1000, ""
    return (
        "upstream",
        _wire_close_code(getattr(upstream, "close_code", None), 1000),
        _truncate_reason(getattr(upstream, "close_reason", "")),
    )


@router.websocket("/stream")
async def audio_stream_proxy(
    websocket: WebSocket,
    token: str | None = Query(None),
    session_id: str | None = Query(None),  # forwarded intact via websocket.url.query
) -> None:
    """Transparent bidirectional WebSocket proxy to Module 34 `/audio/stream`."""
    if not await _validate_ticket(websocket, token):
        return

    settings = get_settings()
    upstream_url = _upstream_ws_url(settings.realtime_audio_url, websocket.url.query)
    headers = _proxy_headers(websocket)
    subprotocols = _requested_subprotocols(websocket)

    connect_kwargs: dict[str, Any] = {
        "additional_headers": headers,
        "compression": None,
        "ping_interval": _UPSTREAM_PING_INTERVAL_S,
        "ping_timeout": _UPSTREAM_PING_TIMEOUT_S,
        "max_size": None,
        "open_timeout": settings.request_timeout,
    }
    if subprotocols:
        connect_kwargs["subprotocols"] = subprotocols

    try:
        upstream = await websockets.connect(upstream_url, **connect_kwargs)
    except ws_exc.InvalidStatus as exc:
        status_code, code, detail = _upstream_denial_status(exc)
        _logger.info("Audio WS upstream rejected upgrade (%s): %s", status_code, exc)
        await _deny(websocket, status_code, code, detail)
        return
    except (asyncio.TimeoutError, TimeoutError) as exc:
        _logger.warning("Audio WS upstream handshake timed out: %s", exc)
        await _deny(websocket, 504, "upstream_timeout", "Real-time audio service did not respond in time")
        return
    except (OSError, ws_exc.WebSocketException) as exc:
        _logger.warning("Audio WS upstream unreachable: %s", exc)
        await _deny(websocket, 503, "upstream_unavailable", "Real-time audio service is unavailable")
        return

    try:
        await websocket.accept(subprotocol=getattr(upstream, "subprotocol", None))
        c2u = asyncio.create_task(_client_to_upstream(websocket, upstream))
        u2c = asyncio.create_task(_upstream_to_client(websocket, upstream))
        done, pending = await asyncio.wait({c2u, u2c}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        closed_by, close_code, close_reason = "upstream", 1000, ""
        for task in done:
            exc = task.exception()
            if exc is not None:
                _logger.warning("Audio WS proxy forwarding error: %r", exc)
                closed_by, close_code, close_reason = "upstream", 1011, "proxy error"
                break
            closed_by, close_code, close_reason = task.result()

        if closed_by == "client":
            with suppress(Exception):
                await asyncio.wait_for(
                    asyncio.shield(upstream.close(code=close_code, reason=close_reason)),
                    timeout=2.0,
                )
        else:
            if websocket.application_state != WebSocketState.DISCONNECTED:
                with suppress(Exception):
                    await websocket.close(code=close_code, reason=close_reason)
    finally:
        try:
            await asyncio.wait_for(asyncio.shield(upstream.close()), timeout=1.0)
        except asyncio.CancelledError:
            transport = getattr(upstream, "transport", None)
            if transport is not None:
                transport.close()
            raise
        except (asyncio.TimeoutError, OSError, ws_exc.WebSocketException):
            transport = getattr(upstream, "transport", None)
            if transport is not None:
                transport.close()
