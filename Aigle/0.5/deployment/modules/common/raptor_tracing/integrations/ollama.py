"""gen_ai.* span attributes for Ollama calls (07, 23): model, num_ctx, think, token counts and Ollama's own timings."""
from __future__ import annotations

OLLAMA_DURATIONS = ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration")


def ollama_span_attributes(operation: str, payload: dict) -> dict:
    """gen_ai.* attributes for an Ollama /api/chat (`chat`) or /api/generate (`text_completion`) payload."""
    attrs = {"gen_ai.system": "ollama", "gen_ai.operation.name": operation,
             "gen_ai.request.model": str(payload.get("model") or "")}
    num_ctx = (payload.get("options") or {}).get("num_ctx")
    if isinstance(num_ctx, int):
        attrs["ollama.num_ctx"] = num_ctx
    if isinstance(payload.get("think"), bool):
        attrs["ollama.think"] = payload["think"]
    return attrs


def record_ollama_response(span, body: dict) -> None:
    """Token counts, done_reason and Ollama's own timings (ns -> ms; load_duration spikes on a reload)."""
    if not span.is_recording():
        return
    if isinstance(body.get("prompt_eval_count"), int):
        span.set_attribute("gen_ai.usage.input_tokens", body["prompt_eval_count"])
    if isinstance(body.get("eval_count"), int):
        span.set_attribute("gen_ai.usage.output_tokens", body["eval_count"])
    if body.get("done_reason"):
        span.set_attribute("ollama.done_reason", str(body["done_reason"]))
    for key in OLLAMA_DURATIONS:
        if isinstance(body.get(key), int):
            span.set_attribute(f"ollama.{key}_ms", round(body[key] / 1e6, 1))
