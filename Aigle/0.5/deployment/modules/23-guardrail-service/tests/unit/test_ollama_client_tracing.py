"""Each guard-model call to Ollama gets a span carrying Ollama's own token counts and timings."""
import asyncio

from app.adapters import ollama_client
from app.adapters.base import GuardRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_REPLY = {"message": {"content": " safe "}, "prompt_eval_count": 180, "eval_count": 2,
          "load_duration": 2_500_000_000, "prompt_eval_duration": 40_000_000,
          "eval_duration": 12_000_000, "total_duration": 2_560_000_000}


def _tracer_with_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def test_call_records_ollama_timings_on_its_span(monkeypatch):
    tracer, exporter = _tracer_with_exporter()
    monkeypatch.setattr(ollama_client, "_tracer", tracer)

    async def fake_post(path, payload, model, label):
        return _REPLY

    monkeypatch.setattr(ollama_client, "_post", fake_post)
    request = GuardRequest(endpoint="chat", payload={"messages": [], "options": {"num_ctx": 4096}})

    assert asyncio.run(ollama_client.call("llama-guard3:8b", request)) == "safe"

    (span,) = exporter.get_finished_spans()
    assert span.name == "ollama chat llama-guard3:8b"
    assert span.attributes["gen_ai.request.model"] == "llama-guard3:8b"
    assert span.attributes["ollama.num_ctx"] == 4096
    assert span.attributes["gen_ai.usage.input_tokens"] == 180
    assert span.attributes["gen_ai.usage.output_tokens"] == 2
    assert span.attributes["ollama.load_duration_ms"] == 2500.0
    assert span.attributes["ollama.total_duration_ms"] == 2560.0


def test_failed_call_still_ends_the_span_with_the_error(monkeypatch):
    tracer, exporter = _tracer_with_exporter()
    monkeypatch.setattr(ollama_client, "_tracer", tracer)

    async def failing_post(path, payload, model, label):
        raise RuntimeError("unreachable")

    monkeypatch.setattr(ollama_client, "_post", failing_post)
    try:
        asyncio.run(ollama_client.call("llama-guard3:8b", GuardRequest(endpoint="generate", payload={})))
    except RuntimeError:
        pass

    (span,) = exporter.get_finished_spans()
    assert span.name == "ollama text_completion llama-guard3:8b"
    assert not span.status.is_ok
    assert "ollama.total_duration_ms" not in span.attributes
