"""Thin Ollama HTTP client — sends whatever payload an adapter's GuardRequest
built, to whichever endpoint it asked for. No model-family logic lives here;
this only knows how to reach Ollama, not how any particular model wants to
be prompted or how to read its output.
"""
from __future__ import annotations

import logging

import httpx
from fastapi import HTTPException
from opentelemetry import trace
from raptor_tracing import ollama_span_attributes, record_ollama_response

from app.adapters.base import GuardRequest
from app.core.config import get_settings

_logger = logging.getLogger(__name__)
_client: httpx.AsyncClient | None = None
_tracer = trace.get_tracer(__name__)


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient()
    return _client


async def close_client() -> None:
    global _client
    if _client and not _client.is_closed:
        await _client.aclose()


async def _post(path: str, payload: dict, model: str, label: str) -> dict:
    settings = get_settings()
    try:
        resp = await get_client().post(
            f"{settings.ollama_url}{path}", json=payload, timeout=settings.request_timeout,
        )
        resp.raise_for_status()
    except httpx.TimeoutException as exc:
        _logger.error("Ollama(%s)%s timed out: %s", model, label, exc)
        raise HTTPException(status_code=503, detail="Ollama request timed out")
    except httpx.RequestError as exc:
        _logger.error("Ollama(%s)%s unreachable: %s", model, label, exc)
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {exc}")
    except httpx.HTTPStatusError as exc:
        _logger.error("Ollama(%s)%s error %s: %s", model, label, exc.response.status_code, exc)
        raise HTTPException(status_code=502, detail=f"Ollama error: {exc.response.status_code}")
    return resp.json()


async def call(model: str, request: GuardRequest, *, label: str = "") -> str:
    """POST `request.payload` (with `model` injected) to the endpoint the
    adapter asked for, returning the model's raw text output."""
    settings = get_settings()
    payload = {"model": model, "keep_alive": settings.ollama_keep_alive, **request.payload}
    # Without num_ctx Ollama picks its own default, which on large-memory hosts is the model's maximum.
    payload["options"] = {"num_ctx": settings.guard_num_ctx, **(payload.get("options") or {})}
    num_ctx = payload["options"]["num_ctx"]
    operation = "chat" if request.endpoint == "chat" else "text_completion"
    with _tracer.start_as_current_span(f"ollama {operation} {model}",
                                       attributes=ollama_span_attributes(operation, payload)) as span:
        if request.endpoint == "chat":
            data = await _post("/api/chat", payload, model, label)
        else:
            data = await _post("/api/generate", payload, model, label)
        record_ollama_response(span, data)
    _warn_if_truncated(data, num_ctx, model, label)
    if request.endpoint == "chat":
        return data.get("message", {}).get("content", "").strip()
    return data.get("response", "").strip()


def _warn_if_truncated(data: dict, num_ctx: int, model: str, label: str) -> None:
    prompt_tokens = data.get("prompt_eval_count")
    if isinstance(prompt_tokens, int) and prompt_tokens >= num_ctx * 0.95:
        _logger.warning(
            "Ollama(%s)%s prompt filled %d of num_ctx=%d tokens; input was likely truncated "
            "and only partly checked -- raise GUARD_NUM_CTX", model, label, prompt_tokens, num_ctx,
        )

