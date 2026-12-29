"""Chat RPC handler (VIE01-599 / RG-11) -- conversational RAG over gRPC.

Chat is built on the same path REST uses: module 13's POST /chat/chat proxies to the chat
service (module 15) at /api/v1/chat, and so does this. The payload is the same too --
`user_id` (always the verified JWT subject, never anything the caller sent), `message` and
`session_id`. gRPC's ChatRequest has no `history` field, so none is sent and module 15 uses
the memory it keeps in Redis for the session.

Delivery is whole-reply: module 15 returns the complete answer in one response (its SSE mode
also computes the whole answer first and only then cuts it into sentences), so there is no
upstream source of incremental tokens. The reply is sent as a single ChatToken with
`is_final = true`. True token-by-token delivery needs module 15 to stream, which is a
separate piece of work; and because the reply is screened before anything is sent, the
client would not see tokens earlier than this anyway.

Output screening matches REST's /chat/chat (module 13's GuardrailMiddleware output check):
the full reply goes to module 23 (`direction=output`, `module="36"`) before the first byte
is sent. `block` -> PERMISSION_DENIED, `redact` -> the redacted text is sent, `warn` ->
passes with a warning logged. Like the REST output check, and unlike the input check
GuardrailInterceptor runs, this one fails CLOSED: when no usable decision comes back (timeout,
connection error, non-2xx, malformed answer) the reply is withheld and the call ends
UNAVAILABLE -- an unscreened answer is never returned. Screening is on exactly when the
interceptor is (GRPC_GATEWAY_GUARDRAIL_ENABLED with a guardrail URL).

Search results module 15 may return (REST resolves them to presigned URLs) are NOT forwarded:
ChatToken has no field for them. `search_triggered` and `tool_calls` are left out for the
same reason.

Upstream errors are mapped to a fixed gRPC code with a fixed message; neither the chat
service's body nor the transport error text ever reaches the caller.
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import httpx
from interceptors.context import request_id_var
from interceptors.errors import (
    DeadlineExceededError,
    InternalError,
    NotFoundError,
    PermissionDeniedError,
    ResourceExhaustedError,
    UnavailableError,
    ValidationError,
)
from raptor.v1 import raptor_pb2

_logger = logging.getLogger("grpc_gateway.chat")

# module 15's own default when no session_id is sent (memory_client.DEFAULT_SESSION_ID).
DEFAULT_SESSION_ID = "default"

_DECISIONS = ("allow", "warn", "redact", "block")

# Chat service HTTP status -> (gRPC error, fixed message). Anything not listed that is >= 500
# is UNAVAILABLE; any other 4xx is INVALID_ARGUMENT. 401/403 are UNAVAILABLE too (the gateway's
# access was refused, not the caller's request).
_STATUS_ERRORS: dict[int, tuple[type, str]] = {
    400: (ValidationError, "The chat request was rejected."),
    404: (NotFoundError, "The chat resource was not found."),
    422: (ValidationError, "The chat request was rejected."),
    429: (ResourceExhaustedError, "The chat service is rate limiting requests."),
    # The gateway's own access to the chat service was refused: not something the caller can fix.
    401: (UnavailableError, "The chat service is unavailable."),
    403: (UnavailableError, "The chat service is unavailable."),
    504: (DeadlineExceededError, "The chat service timed out."),
}


def _upstream_error(status: int):
    if status in _STATUS_ERRORS:
        error_class, message = _STATUS_ERRORS[status]
        return error_class(message)
    if status >= 500:
        return UnavailableError("The chat service is unavailable.")
    return ValidationError("The chat request was rejected.")


class ChatService:
    def __init__(
        self,
        client: httpx.AsyncClient,
        chat_service_url: str,
        timeout_s: float,
        guardrail_url: str = "",
        guardrail_timeout_s: float = 20.0,
    ):
        self._client = client
        self._chat_url = f"{chat_service_url.rstrip('/')}/api/v1/chat"
        self._timeout_s = timeout_s
        self._decide_url = f"{guardrail_url.rstrip('/')}/guardrail/policy/decide" if guardrail_url else ""
        self._guardrail_timeout_s = guardrail_timeout_s

    async def chat(self, request: raptor_pb2.ChatRequest, user: dict[str, str]) -> AsyncIterator[raptor_pb2.ChatToken]:
        if not request.message or not request.message.strip():
            raise ValidationError("message must not be empty.")
        user_id = user["user_id"]  # the verified JWT subject, set by IdentityInterceptor

        data = await self._call_chat_service(user_id, request)
        reply = data.get("response")
        if not isinstance(reply, str):
            _logger.error("chat service answer had no string `response` (request_id=%s)", request_id_var.get())
            raise InternalError("The chat service returned an unexpected answer.")

        session_id = request.session_id or data.get("session_id") or DEFAULT_SESSION_ID
        if not isinstance(session_id, str):
            session_id = DEFAULT_SESSION_ID
        reply = await self._screen_reply(reply, user_id, session_id)
        yield raptor_pb2.ChatToken(token=reply, is_final=True, session_id=session_id)

    async def _call_chat_service(self, user_id: str, request: raptor_pb2.ChatRequest) -> dict:
        payload = {
            "user_id": user_id,
            "message": request.message,
            "history": None,
            "session_id": request.session_id or None,
        }
        headers = {}
        request_id = request_id_var.get()
        if request_id:
            headers["X-Request-ID"] = request_id
        try:
            resp = await self._client.post(self._chat_url, json=payload, headers=headers, timeout=self._timeout_s)
        except httpx.TimeoutException:
            raise DeadlineExceededError("The chat service timed out.") from None
        except httpx.TransportError as exc:
            _logger.warning("chat service unreachable: %s: %s", type(exc).__name__, exc)
            raise UnavailableError("The chat service is unavailable.") from None
        if resp.status_code >= 400:
            _logger.warning("chat service answered HTTP %s (request_id=%s)", resp.status_code, request_id)
            raise _upstream_error(resp.status_code)
        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            _logger.error("chat service answer was not a JSON object (request_id=%s)", request_id)
            raise InternalError("The chat service returned an unexpected answer.")
        return data

    async def _screen_reply(self, reply: str, user_id: str, session_id: str) -> str:
        """The text to send: `reply`, or module 23's redaction of it. Raises on block, and
        when no usable decision comes back (fail closed)."""
        if not self._decide_url or not reply.strip():
            return reply
        body = {
            "content": reply,
            "direction": "output",
            "module": "36",
            "user_id": user_id,
            "session_id": session_id,
        }
        request_id = request_id_var.get()
        if request_id:
            body["request_id"] = request_id
        try:
            resp = await self._client.post(self._decide_url, json=body, timeout=self._guardrail_timeout_s)
            resp.raise_for_status()
            decision = resp.json()
            if not isinstance(decision, dict) or decision.get("decision") not in _DECISIONS:
                raise ValueError("not a valid decision object")
            redacted = decision.get("redacted_content")
            if decision["decision"] == "redact" and not isinstance(redacted, str):
                raise ValueError("redact decision without redacted_content")
            categories = decision.get("categories") or []
            if not isinstance(categories, list):
                raise ValueError("categories is not a list")
        except (httpx.HTTPError, ValueError) as exc:
            _logger.warning("[guardrail] Chat output check failed, withholding the reply (request_id=%s): %s: %s",
                            request_id, type(exc).__name__, exc)
            raise UnavailableError("The reply could not be screened and was withheld.") from None

        verdict = decision["decision"]
        if verdict == "block":
            category = categories[0] if categories else "content_policy"
            _logger.info("[guardrail] Chat output blocked: request_id=%s category=%s", request_id, category)
            raise PermissionDeniedError(f"Policy violation: {category}")
        if verdict == "redact":
            return redacted
        if verdict == "warn":
            _logger.warning("[guardrail] Chat output flagged (warn), passing through: request_id=%s reason=%s",
                            request_id, decision.get("reason"))
        return reply


__all__ = ["DEFAULT_SESSION_ID", "ChatService"]
