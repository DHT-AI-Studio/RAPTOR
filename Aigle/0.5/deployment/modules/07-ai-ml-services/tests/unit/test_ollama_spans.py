"""Each Ollama generate / chat call (streamed or not) is one gen_ai span with tokens and Ollama's timings."""
from unittest.mock import patch

import pytest
import requests
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from src.inference.adapters import ollama as ollama_mod
from src.inference.adapters.ollama import OllamaAdapter
from src.inference.exceptions import RuntimeUnavailableError
from src.inference.spec import ModelSpec
from tests.unit.test_ollama_adapter import POST, _Resp

DONE = {"done": True, "done_reason": "stop", "prompt_eval_count": 1200, "eval_count": 350,
        "load_duration": 2_000_000, "prompt_eval_duration": 400_000_000, "eval_duration": 7_000_000_000,
        "total_duration": 7_500_000_000}


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(ollama_mod, "_tracer", provider.get_tracer("test"))
    yield exporter
    provider.shutdown()


@pytest.fixture
def ad():
    return OllamaAdapter(config={"base_url": "http://ollama:11434", "keep_alive": 300, "timeout": 5})


def _spec():
    return ModelSpec(model_name="m", version="1", task_family="text-generation", runtime="ollama",
                     physical_path="gemma4:12b", ollama_model_name="gemma4:12b")


def _only(spans):
    (span,) = spans.get_finished_spans()
    return span


def test_chat_span_carries_request_and_usage(ad, spans):
    body = {"message": {"role": "assistant", "content": "hi"}, **DONE}
    with patch(POST, return_value=_Resp(body)):
        ad.infer("gemma4:12b", _spec(), {"messages": [{"role": "user", "content": "q"}]}, {"num_ctx": 32768})
    span = _only(spans)
    assert span.name == "ollama chat gemma4:12b"
    a = span.attributes
    assert (a["gen_ai.system"], a["gen_ai.request.model"], a["ollama.num_ctx"], a["ollama.think"]) == \
        ("ollama", "gemma4:12b", 32768, False)
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"], a["ollama.done_reason"]) == (1200, 350, "stop")
    assert (a["ollama.eval_duration_ms"], a["ollama.load_duration_ms"]) == (7000.0, 2.0)


def test_generate_span_and_think_flag(ad, spans):
    with patch(POST, return_value=_Resp({"response": "x", **DONE})):
        ad.infer("gemma4:12b", _spec(), {"inputs": "q"}, {"think": True})
    span = _only(spans)
    assert span.name == "ollama text_completion gemma4:12b" and span.attributes["ollama.think"] is True


def test_stream_span_ends_with_the_final_chunk(ad, spans):
    lines = [{"message": {"content": "he"}, "done": False}, {"message": {"content": "llo"}, **DONE}]
    with patch(POST, return_value=_Resp(lines=lines)):
        gen = ad.infer_stream("gemma4:12b", _spec(), {"messages": [{"role": "user", "content": "q"}]}, {})
        assert spans.get_finished_spans() == ()          # still open while streaming
        out = list(gen)
    assert out[:2] == ["he", "llo"]
    span = _only(spans)
    assert span.name == "ollama chat gemma4:12b" and span.attributes["gen_ai.usage.output_tokens"] == 350


def test_failures_end_the_span_as_an_error(ad, spans):
    with patch(POST, side_effect=requests.ConnectionError("refused")), pytest.raises(RuntimeUnavailableError):
        ad.infer("gemma4:12b", _spec(), {"inputs": "q"}, {})
    with patch(POST, return_value=_Resp(lines=[{"message": {"content": "a"}, "done": False},
                                               requests.ConnectionError("reset")])):
        gen = ad.infer_stream("gemma4:12b", _spec(), {"messages": [{"role": "user", "content": "q"}]}, {})
        with pytest.raises(RuntimeUnavailableError):
            list(gen)
    assert [s.status.status_code for s in spans.get_finished_spans()] == [StatusCode.ERROR, StatusCode.ERROR]


def test_embeddings_get_no_gen_ai_span(ad, spans):
    with patch(POST, return_value=_Resp({"embeddings": [[0.1]], "prompt_eval_count": 1})):
        ad.infer("bge", ModelSpec(model_name="e", version="1", task_family="embedding", runtime="ollama",
                                  physical_path="bge", ollama_model_name="bge"), {"inputs": "q"}, {})
    assert spans.get_finished_spans() == ()
