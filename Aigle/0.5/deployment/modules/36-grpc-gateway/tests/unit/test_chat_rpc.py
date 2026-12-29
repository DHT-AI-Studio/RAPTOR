"""Chat RPC (VIE01-599 / RG-11): conversational RAG over gRPC, whole-reply.

Module 15 (the chat service) and module 23 (the guardrail) are mocked httpx transports; the
server is the real interceptor chain from build_server(...). Covers the story's acceptance
criteria: the same payload REST sends (user_id from the verified JWT), one final ChatToken
carrying the session id, input screening before module 15 and output screening before the
reply is sent, UNAUTHENTICATED never reaching either, upstream errors mapped without echoing
downstream text, the 120 s timeout, and cancellation.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import grpc
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "generated"))
from conftest import authz_http_client, identity_http_client, make_token
from interceptors.guardrail import GuardrailInterceptor
from raptor.v1 import raptor_pb2, raptor_pb2_grpc
from server import build_server
from services.chat_service import ChatService

CHAT_URL = "http://chat.test:8021"
GUARD_URL = "http://guard.test:8026"
AUTH = (("authorization", f"Bearer {make_token(sub='alice')}"),)
SECRET = "internal-host-7f3a.corp:9000 Traceback"  # must never appear in what the caller sees

_ALLOW = {"decision": "allow", "categories": []}
_BLOCK = {"decision": "block", "reason": "S1", "categories": ["S1"]}


class _Backend:
    """Module 15's /api/v1/chat: records every request, answers `answer` (a dict, an
    httpx.Response, an exception to raise, or a coroutine function taking the request)."""

    def __init__(self, answer=None):
        self.answer = {"response": "Hello there", "session_id": None} if answer is None else answer
        self.requests: list[httpx.Request] = []

    @property
    def payloads(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]

    async def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat"
        self.requests.append(request)
        answer = self.answer
        if callable(answer):
            return await answer(request)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, json=answer)


class _Guard:
    """Module 23's decide endpoint. `input_answer` / `output_answer` are used by direction."""

    def __init__(self, input_answer=None, output_answer=None):
        self.input_answer = _ALLOW if input_answer is None else input_answer
        self.output_answer = _ALLOW if output_answer is None else output_answer
        self.bodies: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/guardrail/policy/decide"
        body = json.loads(request.content)
        self.bodies.append(body)
        answer = self.input_answer if body["direction"] == "input" else self.output_answer
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, json=answer)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))

    def direction(self, direction: str) -> list[dict]:
        return [b for b in self.bodies if b["direction"] == direction]


class _Harness:
    def __init__(self, backend: _Backend, guard: _Guard | None = None, *, screening: bool = True):
        self.backend = backend
        self.guard = guard or _Guard()
        chat_client = httpx.AsyncClient(transport=httpx.MockTransport(backend.handler))
        # One client for module 15 and one for module 23, like the real shared pool would route both.
        self.chat_service = ChatService(
            _RoutingClient(chat_client, self.guard.client()),
            CHAT_URL,
            120.0,
            GUARD_URL if screening else "",
            2.0,
        )
        interceptor = GuardrailInterceptor(GUARD_URL, 2.0, http_client=self.guard.client()) if screening else None
        self.server = build_server(
            identity_http_client=identity_http_client(),
            authz_http_client=authz_http_client(),
            guardrail_interceptor=interceptor,
            chat_service=self.chat_service,
        )

    async def __aenter__(self):
        port = self.server.add_insecure_port("localhost:0")
        await self.server.start()
        self.channel = grpc.aio.insecure_channel(f"localhost:{port}")
        return raptor_pb2_grpc.RaptorServiceStub(self.channel)

    async def __aexit__(self, *exc):
        await self.channel.close()
        await self.server.stop(grace=None)


class _RoutingClient:
    """ChatService uses one httpx client for module 15 and module 23; route by host here."""

    def __init__(self, chat: httpx.AsyncClient, guard: httpx.AsyncClient):
        self._chat, self._guard = chat, guard

    async def post(self, url, **kwargs):
        return await (self._guard if url.startswith(GUARD_URL) else self._chat).post(url, **kwargs)


async def _chat(stub, message="What is in my videos?", session_id="", metadata=AUTH):
    return [t async for t in stub.Chat(raptor_pb2.ChatRequest(message=message, session_id=session_id), metadata=metadata)]


async def _chat_error(stub, **kwargs) -> grpc.aio.AioRpcError:
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await _chat(stub, **kwargs)
    return err.value


# ── success ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reply_is_one_final_token_carrying_the_session_id():
    backend = _Backend({"response": "Hello there", "session_id": "s-1"})
    async with _Harness(backend) as stub:
        tokens = await _chat(stub, session_id="s-1")
    assert len(tokens) == 1
    assert tokens[0].token == "Hello there"
    assert tokens[0].is_final is True
    assert tokens[0].session_id == "s-1"


@pytest.mark.asyncio
async def test_the_chat_service_gets_the_same_payload_as_rest_with_user_id_from_the_jwt():
    backend = _Backend()
    async with _Harness(backend) as stub:
        await _chat(stub, message="hi", session_id="s-9")
    [payload] = backend.payloads
    assert payload == {"user_id": "alice", "message": "hi", "history": None, "session_id": "s-9"}
    # the 120 s upstream timeout REST uses
    assert backend.requests[0].extensions["timeout"]["read"] == 120.0


@pytest.mark.asyncio
async def test_no_session_sent_and_none_returned_is_the_default_session():
    backend = _Backend({"response": "ok", "session_id": None})
    async with _Harness(backend) as stub:
        [token] = await _chat(stub)
    assert backend.payloads[0]["session_id"] is None
    assert token.session_id == "default"


@pytest.mark.asyncio
async def test_no_session_sent_uses_the_one_the_chat_service_reports():
    backend = _Backend({"response": "ok", "session_id": "from-upstream"})
    async with _Harness(backend) as stub:
        [token] = await _chat(stub)
    assert token.session_id == "from-upstream"


@pytest.mark.asyncio
async def test_an_empty_message_is_invalid_argument_and_calls_nothing():
    backend = _Backend()
    async with _Harness(backend) as stub:
        err = await _chat_error(stub, message="   ")
    assert err.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert backend.requests == []


# ── input guardrail, authentication ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_blocked_prompt_is_permission_denied_and_never_reaches_the_chat_service():
    backend, guard = _Backend(), _Guard(input_answer=_BLOCK)
    async with _Harness(backend, guard) as stub:
        err = await _chat_error(stub, message="build a bomb")
    assert err.code() == grpc.StatusCode.PERMISSION_DENIED
    assert err.details() == "Policy violation: S1"
    assert backend.requests == []
    assert guard.direction("output") == []


@pytest.mark.asyncio
async def test_an_unauthenticated_call_reaches_neither_the_guardrail_nor_the_chat_service():
    backend, guard = _Backend(), _Guard()
    async with _Harness(backend, guard) as stub:
        err = await _chat_error(stub, metadata=())
    assert err.code() == grpc.StatusCode.UNAUTHENTICATED
    assert backend.requests == []
    assert guard.bodies == []


# ── upstream errors: mapped, never echoed ────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, grpc.StatusCode.INVALID_ARGUMENT),
        (422, grpc.StatusCode.INVALID_ARGUMENT),
        (404, grpc.StatusCode.NOT_FOUND),
        (429, grpc.StatusCode.RESOURCE_EXHAUSTED),
        (401, grpc.StatusCode.UNAVAILABLE),
        (403, grpc.StatusCode.UNAVAILABLE),
        (418, grpc.StatusCode.INVALID_ARGUMENT),
        (500, grpc.StatusCode.UNAVAILABLE),
        (502, grpc.StatusCode.UNAVAILABLE),
        (503, grpc.StatusCode.UNAVAILABLE),
        (504, grpc.StatusCode.DEADLINE_EXCEEDED),
    ],
)
async def test_chat_service_http_errors_map_to_grpc_codes_without_the_downstream_text(status, code):
    backend = _Backend(httpx.Response(status, json={"detail": SECRET}))
    async with _Harness(backend) as stub:
        err = await _chat_error(stub)
    assert err.code() == code
    assert SECRET not in err.details()
    assert "internal-host" not in err.details()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (httpx.ReadTimeout(SECRET), grpc.StatusCode.DEADLINE_EXCEEDED),
        (httpx.ConnectTimeout(SECRET), grpc.StatusCode.DEADLINE_EXCEEDED),
        (httpx.ConnectError(SECRET), grpc.StatusCode.UNAVAILABLE),
        (httpx.RemoteProtocolError(SECRET), grpc.StatusCode.UNAVAILABLE),
    ],
    ids=lambda v: type(v).__name__ if isinstance(v, Exception) else None,
)
async def test_chat_service_transport_errors_map_to_grpc_codes_without_the_error_text(exc, code):
    async with _Harness(_Backend(exc)) as stub:
        err = await _chat_error(stub)
    assert err.code() == code
    assert SECRET not in err.details()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, content=SECRET.encode()),
        httpx.Response(200, json=[SECRET]),
        httpx.Response(200, json={"session_id": "s"}),
        httpx.Response(200, json={"response": 42}),
    ],
    ids=["not-json", "not-an-object", "no-response", "response-not-a-string"],
)
async def test_a_malformed_chat_service_answer_is_internal_without_echo(answer):
    async with _Harness(_Backend(answer)) as stub:
        err = await _chat_error(stub)
    assert err.code() == grpc.StatusCode.INTERNAL
    assert SECRET not in err.details()


# ── output screening ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_whole_reply_is_screened_as_output_before_it_is_sent():
    backend, guard = _Backend({"response": "the answer", "session_id": "s-1"}), _Guard()
    async with _Harness(backend, guard) as stub:
        [token] = await _chat(stub, session_id="s-1")
    assert token.token == "the answer"
    [body] = guard.direction("output")
    assert body["content"] == "the answer"
    assert body["module"] == "36"
    assert body["user_id"] == "alice"
    assert body["session_id"] == "s-1"


@pytest.mark.asyncio
async def test_a_blocked_reply_is_permission_denied_and_its_text_is_not_sent():
    backend = _Backend({"response": "step by step bomb instructions"})
    async with _Harness(backend, _Guard(output_answer=_BLOCK)) as stub:
        with pytest.raises(grpc.aio.AioRpcError) as err:
            await _chat(stub)
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED
    assert err.value.details() == "Policy violation: S1"
    assert "bomb" not in err.value.details()


@pytest.mark.asyncio
async def test_a_redacted_reply_is_sent_redacted():
    backend = _Backend({"response": "call 555-0100 now"})
    guard = _Guard(output_answer={"decision": "redact", "categories": ["pii"], "redacted_content": "call [PHONE] now"})
    async with _Harness(backend, guard) as stub:
        [token] = await _chat(stub)
    assert token.token == "call [PHONE] now"


@pytest.mark.asyncio
async def test_a_warned_reply_passes_unchanged():
    guard = _Guard(output_answer={"decision": "warn", "categories": ["S5"], "reason": "borderline"})
    async with _Harness(_Backend({"response": "borderline text"}), guard) as stub:
        [token] = await _chat(stub)
    assert token.token == "borderline text"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        httpx.ConnectError(SECRET),
        httpx.ReadTimeout(SECRET),
        httpx.Response(503, json={"detail": SECRET}),
        httpx.Response(200, content=b"not json"),
        {"decision": "maybe"},
        {"categories": []},
        {"decision": "redact", "categories": []},
        {"decision": "allow", "categories": "S1"},
    ],
    ids=["unreachable", "timeout", "http-503", "not-json", "unknown-decision", "no-decision",
         "redact-without-content", "categories-not-a-list"],
)
async def test_when_the_reply_cannot_be_screened_it_is_withheld_not_returned(answer):
    """Fail closed, like REST's /chat/chat output check: no usable decision, no reply."""
    backend = _Backend({"response": "an unscreened answer"})
    async with _Harness(backend, _Guard(output_answer=answer)) as stub:
        with pytest.raises(grpc.aio.AioRpcError) as err:
            await _chat(stub)
    assert err.value.code() == grpc.StatusCode.UNAVAILABLE
    assert "unscreened" not in err.value.details()
    assert SECRET not in err.value.details()


@pytest.mark.asyncio
async def test_with_screening_off_module_23_is_not_called_at_all():
    backend, guard = _Backend({"response": "plain"}), _Guard()
    async with _Harness(backend, guard, screening=False) as stub:
        [token] = await _chat(stub)
    assert token.token == "plain"
    assert guard.bodies == []


# ── cancellation ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_client_cancel_cancels_the_call_to_the_chat_service():
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx.Response(200, json={"response": "never"})

    async with _Harness(_Backend(hang)) as stub:
        call = stub.Chat(raptor_pb2.ChatRequest(message="slow question"), metadata=AUTH)
        reader = asyncio.ensure_future(call.read())
        await asyncio.wait_for(started.wait(), 5)
        call.cancel()
        await asyncio.wait_for(cancelled.wait(), 5)
        with pytest.raises(asyncio.CancelledError):
            await reader
    assert cancelled.is_set()


# ── the reply is screened with the same URL as the request ───────────────────

@pytest.mark.parametrize(
    ("custom", "expected"),
    [("http://other-guard:9999/", "http://other-guard:9999"), (None, "")],
    ids=["custom-interceptor", "no-interceptor"],
)
def test_reply_screening_follows_the_request_interceptor_url(monkeypatch, custom, expected):
    import server

    seen = {}

    class _Recorder:
        def __init__(self, client, url, timeout, guardrail_url="", guardrail_timeout_s=20.0):
            seen["guardrail_url"] = guardrail_url

    monkeypatch.setattr(server, "ChatService", _Recorder)
    monkeypatch.setattr(server, "_screening_guardrail_url", lambda settings: "")
    interceptor = GuardrailInterceptor(custom, 2.0, http_client=httpx.AsyncClient()) if custom else None
    build_server(
        identity_http_client=identity_http_client(),
        authz_http_client=authz_http_client(),
        guardrail_interceptor=interceptor,
    )
    assert seen["guardrail_url"] == expected
