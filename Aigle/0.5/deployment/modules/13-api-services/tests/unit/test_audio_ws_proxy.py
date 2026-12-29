"""RA-7 / VIE01-300: Unit tests for Module 13's real-time audio WebSocket proxy.

Verifies `/api/{v}/audio/stream`:
- Pre-Upgrade Redis ticket validation (`rt:ws_ticket:{token}`) -> HTTP 401 on missing/unknown/expired
  ticket, HTTP 503 on Redis failure, and ticket is NEVER consumed by the gateway.
- Query parameter forwarding (`token`, `session_id` for RESUME).
- Transparent, unbuffered bidirectional binary + text frame forwarding against a real upstream
  `websockets` server.
- `X-Real-IP` and `X-Forwarded-For` headers on the upstream handshake, while spoofed CF-3 headers
  are stripped at ingress and never forwarded.
- Bidirectional close propagation (including Module 34 custom 44xx close codes).
- Upstream pre-Upgrade denial (401 / 503) and unreachable (503) handling without upgrading.
- End-to-end ASGI denial response over real `uvicorn` (confirms no duplicate `Content-Length`).
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')
os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://auth:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://keycloak:8080")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pytest
import uvicorn
import websockets
import websockets.exceptions as ws_exc
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app as gateway_app
from app.middlewares import processing_restriction as pr_mod
from app.routers import audio as audio_router_mod
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect
from websockets.datastructures import Headers
from websockets.http11 import Response as WsHttpResponse

_V = get_settings().api_version
_WS_PATH = f"/api/{_V}/audio/stream"
_TOKEN_PATH = f"/api/{_V}/audio/session/token"


class FakeRedis:
    """Minimal async Redis double supporting `exists` and recording mutations."""

    def __init__(self, keys: set[str] | None = None, *, fail: bool = False) -> None:
        self.keys: set[str] = set(keys or ())
        self.fail = fail
        self.exists_calls: list[str] = []
        self.mutated = False

    async def exists(self, key: str) -> int:
        self.exists_calls.append(key)
        if self.fail:
            raise ConnectionError("redis down")
        return 1 if key in self.keys else 0

    async def delete(self, *keys: str) -> int:
        self.mutated = True
        raise AssertionError("gateway must never delete/consume WS tickets")

    async def getdel(self, key: str) -> Any:
        self.mutated = True
        raise AssertionError("gateway must never getdel/consume WS tickets")


class UpstreamWsServer:
    """Real local `websockets` server running in a background event-loop thread."""

    def __init__(self, handler, process_request=None) -> None:
        self._handler = handler
        self._process_request = process_request
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self.port = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        async with websockets.serve(
            self._handler,
            "127.0.0.1",
            0,
            process_request=self._process_request,
        ) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop.wait()

    def start(self) -> str:
        self._thread.start()
        assert self._ready.wait(timeout=5.0), "upstream WS server failed to start"
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=5.0)
        self._loop.close()


@pytest.fixture
def set_gateway_state():
    settings = get_settings()
    orig_url = settings.realtime_audio_url
    orig_redis = getattr(gateway_app.state, "redis_client", None)

    def _apply(*, redis: Any, realtime_audio_url: str | None = None) -> None:
        gateway_app.state.redis_client = redis
        if realtime_audio_url is not None:
            settings.realtime_audio_url = realtime_audio_url

    yield _apply
    settings.realtime_audio_url = orig_url
    gateway_app.state.redis_client = orig_redis


def test_upstream_ws_url_scheme_conversion():
    fn = audio_router_mod._upstream_ws_url
    assert fn("http://raptor-realtime-audio:8034", "token=abc") == (
        "ws://raptor-realtime-audio:8034/audio/stream?token=abc"
    )
    assert fn("https://audio.internal:8443/", "token=abc&session_id=s1") == (
        "wss://audio.internal:8443/audio/stream?token=abc&session_id=s1"
    )
    assert fn("ws://realtime-audio:8034/", "") == "ws://realtime-audio:8034/audio/stream"


def test_missing_ticket_denied_401_before_upgrade(monkeypatch, set_gateway_state):
    def poison(*args, **kwargs):
        raise AssertionError("upstream contacted before ticket validation")

    monkeypatch.setattr(audio_router_mod.websockets, "connect", poison)
    redis = FakeRedis({"rt:ws_ticket:good-ticket"})
    set_gateway_state(redis=redis)

    client = TestClient(gateway_app)
    with pytest.raises(WebSocketDenialResponse) as exc_info:
        with client.websocket_connect(_WS_PATH):
            pass
    assert exc_info.value.status_code == 401
    assert redis.exists_calls == []


def test_expired_or_unknown_ticket_denied_401_before_upgrade(monkeypatch, set_gateway_state):
    def poison(*args, **kwargs):
        raise AssertionError("upstream contacted with invalid ticket")

    monkeypatch.setattr(audio_router_mod.websockets, "connect", poison)
    redis = FakeRedis({"rt:ws_ticket:good-ticket"})
    set_gateway_state(redis=redis)

    client = TestClient(gateway_app)
    with pytest.raises(WebSocketDenialResponse) as exc_info:
        with client.websocket_connect(f"{_WS_PATH}?token=expired-or-wrong"):
            pass
    assert exc_info.value.status_code == 401
    assert redis.exists_calls == ["rt:ws_ticket:expired-or-wrong"]


def test_redis_unavailable_denied_503_fail_closed(monkeypatch, set_gateway_state):
    def poison(*args, **kwargs):
        raise AssertionError("upstream contacted when Redis check failed")

    monkeypatch.setattr(audio_router_mod.websockets, "connect", poison)
    redis = FakeRedis(fail=True)
    set_gateway_state(redis=redis)

    client = TestClient(gateway_app)
    with pytest.raises(WebSocketDenialResponse) as exc_info:
        with client.websocket_connect(f"{_WS_PATH}?token=any-ticket"):
            pass
    assert exc_info.value.status_code == 503


def test_bidirectional_binary_and_text_forwarding_and_headers(set_gateway_state):
    captured: dict[str, Any] = {}
    upstream_closed = threading.Event()

    async def echo_handler(ws):
        captured["path"] = ws.request.path
        captured["headers"] = {k.lower(): v for k, v in ws.request.headers.raw_items()}
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    await ws.send(b"echo:" + msg)
                else:
                    data = json.loads(msg)
                    await ws.send(json.dumps({"ack": data}))
        finally:
            captured["close_code"] = ws.close_code
            upstream_closed.set()

    upstream = UpstreamWsServer(echo_handler)
    base_url = upstream.start()
    try:
        redis = FakeRedis({"rt:ws_ticket:tok-123"})
        set_gateway_state(redis=redis, realtime_audio_url=base_url)

        client = TestClient(gateway_app)
        with client.websocket_connect(
            f"{_WS_PATH}?token=tok-123&session_id=sess-9",
            headers={
                "X-Forwarded-For": "198.51.100.1, 203.0.113.5",
                "X-Real-IP": "1.2.3.4",
                "X-User-ID": "spoofed-attacker",
                "X-Internal-Token": "spoofed-secret",
                "X-Request-ID": "rid-ws-1",
            },
        ) as ws:
            # Ticket checked in Redis but NOT consumed by gateway
            assert "rt:ws_ticket:tok-123" in redis.keys
            assert not redis.mutated

            ws.send_text(json.dumps({"type": "CONFIG", "codec": "pcm", "sample_rate": 16000}))
            assert json.loads(ws.receive_text()) == {
                "ack": {"type": "CONFIG", "codec": "pcm", "sample_rate": 16000}
            }

            chunk_a = bytes(range(256)) * 4
            chunk_b = b"\x00\xff" * 512
            ws.send_bytes(chunk_a)
            assert ws.receive_bytes() == b"echo:" + chunk_a
            ws.send_bytes(chunk_b)
            assert ws.receive_bytes() == b"echo:" + chunk_b

        assert upstream_closed.wait(timeout=3.0), "client close did not propagate to upstream"
        assert captured["path"] == "/audio/stream?token=tok-123&session_id=sess-9"
        assert captured["headers"]["x-real-ip"] == "203.0.113.5"
        assert captured["headers"]["x-forwarded-for"].startswith("198.51.100.1, 203.0.113.5, ")
        assert captured["headers"]["x-request-id"] == "rid-ws-1"
        assert "x-user-id" not in captured["headers"]
        assert "x-internal-token" not in captured["headers"]
        assert captured["close_code"] == 1000
    finally:
        upstream.stop()


def test_direct_client_sets_x_real_ip_and_x_forwarded_for(set_gateway_state):
    captured: dict[str, Any] = {}

    async def handler(ws):
        captured["headers"] = {k.lower(): v for k, v in ws.request.headers.raw_items()}
        await ws.send("ok")
        await ws.close(1000, "done")

    upstream = UpstreamWsServer(handler)
    base_url = upstream.start()
    try:
        redis = FakeRedis({"rt:ws_ticket:direct-tok"})
        set_gateway_state(redis=redis, realtime_audio_url=base_url)

        client = TestClient(gateway_app)
        with client.websocket_connect(
            f"{_WS_PATH}?token=direct-tok",
            headers={"X-Real-IP": "198.51.100.99"},
        ) as ws:
            assert ws.receive_text() == "ok"

        assert captured["headers"]["x-real-ip"] == "testclient"
        assert captured["headers"]["x-forwarded-for"] == "testclient"
    finally:
        upstream.stop()


def test_upstream_close_code_propagates_to_client(set_gateway_state):
    async def close_4400_handler(ws):
        await ws.send(json.dumps({"type": "ERROR", "code": "invalid_config"}))
        await ws.close(4400, "invalid_config")

    upstream = UpstreamWsServer(close_4400_handler)
    base_url = upstream.start()
    try:
        redis = FakeRedis({"rt:ws_ticket:tok-4400"})
        set_gateway_state(redis=redis, realtime_audio_url=base_url)

        client = TestClient(gateway_app)
        with client.websocket_connect(f"{_WS_PATH}?token=tok-4400") as ws:
            msg = json.loads(ws.receive_text())
            assert msg["code"] == "invalid_config"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_text()
            assert exc_info.value.code == 4400
    finally:
        upstream.stop()


@pytest.mark.parametrize("upstream_status", [401, 503])
def test_upstream_upgrade_denial_propagated_before_accept(set_gateway_state, upstream_status):
    async def reject_request(_connection, _request):
        return WsHttpResponse(
            upstream_status,
            "Rejected",
            Headers([("Content-Type", "application/json")]),
            b'{"error":"denied"}',
        )

    async def unused_handler(ws):
        await ws.close()

    upstream = UpstreamWsServer(unused_handler, process_request=reject_request)
    base_url = upstream.start()
    try:
        redis = FakeRedis({"rt:ws_ticket:tok-deny"})
        set_gateway_state(redis=redis, realtime_audio_url=base_url)

        client = TestClient(gateway_app)
        with pytest.raises(WebSocketDenialResponse) as exc_info:
            with client.websocket_connect(f"{_WS_PATH}?token=tok-deny"):
                pass
        assert exc_info.value.status_code == upstream_status
        assert "rt:ws_ticket:tok-deny" in redis.keys
    finally:
        upstream.stop()


def test_upstream_unreachable_returns_503_before_upgrade(set_gateway_state):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    redis = FakeRedis({"rt:ws_ticket:tok-down"})
    set_gateway_state(redis=redis, realtime_audio_url=f"http://127.0.0.1:{unused_port}")

    client = TestClient(gateway_app)
    with pytest.raises(WebSocketDenialResponse) as exc_info:
        with client.websocket_connect(f"{_WS_PATH}?token=tok-down"):
            pass
    assert exc_info.value.status_code == 503


def test_uvicorn_real_http_401_denial_and_binary_proxy(set_gateway_state):
    """Run the real gateway app on uvicorn (ephemeral port) and hit it with a real
    `websockets.connect` client to verify ASGI denial responses have valid HTTP headers
    (no duplicate Content-Length) and live bidirectional proxying works end-to-end."""
    async def echo_handler(ws):
        async for msg in ws:
            await ws.send(msg)

    upstream = UpstreamWsServer(echo_handler)
    base_url = upstream.start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        gw_port = sock.getsockname()[1]

    # Build a minimal uvicorn server around the real gateway app (skipping external Kafka/Redis lifespan)
    orig_lifespan = gateway_app.router.lifespan_context
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _noop_lifespan(_app):
        yield

    gateway_app.router.lifespan_context = _noop_lifespan
    redis = FakeRedis({"rt:ws_ticket:live-tok"})
    set_gateway_state(redis=redis, realtime_audio_url=base_url)

    config = uvicorn.Config(gateway_app, host="127.0.0.1", port=gw_port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started, "uvicorn failed to start"

        async def _exercise() -> None:
            # 1) Invalid ticket -> real HTTP 401 (no duplicate Content-Length parse error)
            with pytest.raises(ws_exc.InvalidStatus) as exc_info:
                async with websockets.connect(f"ws://127.0.0.1:{gw_port}{_WS_PATH}?token=bad"):
                    pass
            assert exc_info.value.response.status_code == 401

            # 2) Valid ticket -> real binary + text echo
            async with websockets.connect(f"ws://127.0.0.1:{gw_port}{_WS_PATH}?token=live-tok") as ws:
                await ws.send(b"\x01\x02\x03\x04")
                assert await ws.recv() == b"\x01\x02\x03\x04"
                await ws.send("hello")
                assert await ws.recv() == "hello"

        asyncio.run(_exercise())
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        gateway_app.router.lifespan_context = orig_lifespan
        upstream.stop()


# ---------------------------------------------------------------- POST /audio/session/token


def test_session_token_requires_bearer_before_upstream_call(monkeypatch):
    def poison(*args, **kwargs):
        raise AssertionError("upstream contacted without auth")

    monkeypatch.setattr(audio_router_mod.httpx, "AsyncClient", poison)
    orig_http = getattr(gateway_app.state, "http_client", None)
    gateway_app.state.http_client = None
    try:
        resp = TestClient(gateway_app).post(_TOKEN_PATH)
        assert resp.status_code == 401
    finally:
        gateway_app.state.http_client = orig_http


def test_session_token_proxies_bearer_and_strips_spoofed_headers(monkeypatch):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"token": "ws-ticket-xyz", "expires_in": 30})

    orig_http = getattr(gateway_app.state, "http_client", None)
    orig_override = gateway_app.dependency_overrides.get(get_current_user)
    gateway_app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gateway_app.dependency_overrides[get_current_user] = lambda: {"sub": "user-42"}
    try:
        resp = TestClient(gateway_app).post(
            _TOKEN_PATH,
            headers={
                "Authorization": "Bearer jwt-abc",
                "X-Request-ID": "rid-tok-1",
                "X-User-ID": "spoofed",
                "X-Internal-Token": "spoofed-secret",
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {"token": "ws-ticket-xyz", "expires_in": 30}
        assert len(seen) == 1
        assert seen[0].method == "POST"
        assert seen[0].url.path == "/audio/session/token"
        assert seen[0].headers["authorization"] == "Bearer jwt-abc"
        assert seen[0].headers["x-request-id"] == "rid-tok-1"
        assert "x-user-id" not in seen[0].headers
        assert "x-internal-token" not in seen[0].headers
    finally:
        gateway_app.state.http_client = orig_http
        if orig_override is None:
            gateway_app.dependency_overrides.pop(get_current_user, None)
        else:
            gateway_app.dependency_overrides[get_current_user] = orig_override


def test_session_token_upstream_unreachable_returns_503():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("module 34 down", request=request)

    orig_http = getattr(gateway_app.state, "http_client", None)
    orig_override = gateway_app.dependency_overrides.get(get_current_user)
    gateway_app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gateway_app.dependency_overrides[get_current_user] = lambda: {"sub": "user-42"}
    try:
        resp = TestClient(gateway_app).post(_TOKEN_PATH, headers={"Authorization": "Bearer jwt-abc"})
        assert resp.status_code == 503
        assert resp.json()["type"] == "urn:raptor:error:upstream_unavailable"
    finally:
        gateway_app.state.http_client = orig_http
        if orig_override is None:
            gateway_app.dependency_overrides.pop(get_current_user, None)
        else:
            gateway_app.dependency_overrides[get_current_user] = orig_override


def test_session_token_blocked_by_gdpr_processing_restriction(monkeypatch):
    async def fake_verify_jwt(_request, settings=None):
        return {"sub": "restricted-user"}

    async def fake_is_restricted(_client, user_id: str) -> bool:
        assert user_id == "restricted-user"
        return True

    def poison_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Module 34 must not be called for a GDPR-restricted user")

    monkeypatch.setattr(pr_mod, "verify_jwt", fake_verify_jwt)
    monkeypatch.setattr(pr_mod, "is_restricted", fake_is_restricted)
    orig_http = getattr(gateway_app.state, "http_client", None)
    gateway_app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(poison_handler))
    try:
        resp = TestClient(gateway_app).post(_TOKEN_PATH, headers={"Authorization": "Bearer jwt-abc"})
        assert resp.status_code == 451
        assert resp.json()["reason"] == "processing_restricted"
    finally:
        gateway_app.state.http_client = orig_http
