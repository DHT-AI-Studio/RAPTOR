"""TRACING_ENABLED: off by default; on, OTLP export with the server-rooted sampler and the app and clients instrumented."""
import pytest
import raptor_tracing as tracing
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace.sampling import Decision
from opentelemetry.trace import (
    NonRecordingSpan,
    SpanContext,
    SpanKind,
    TraceFlags,
    set_span_in_context,
)
from raptor_tracing import provider as tracing_provider
from raptor_tracing.instrumentation import (
    http_clients,
    kafka,
    log_correlation,
    thread_pools,
)


def _capture(monkeypatch):
    captured, instrumented = {}, []
    monkeypatch.setenv("TRACING_ENABLED", "true")
    monkeypatch.setenv("OTLP_TRACES_ENDPOINT", "http://tempo:4318/v1/traces")
    monkeypatch.setattr(trace, "set_tracer_provider", lambda p: captured.setdefault("provider", p))
    monkeypatch.setattr(FastAPIInstrumentor, "instrument_app", lambda app, **kw: instrumented.append((app, kw)))
    monkeypatch.setattr(HTTPXClientInstrumentor, "instrument", lambda self, **kw: instrumented.append("httpx"))
    monkeypatch.setattr(kafka, "instrument_kafka", lambda: instrumented.append("kafka"))
    monkeypatch.setattr(log_correlation, "instrument_logging", lambda: instrumented.append("logging"))
    monkeypatch.setattr(thread_pools, "instrument_thread_pools", lambda: instrumented.append("threads"))
    monkeypatch.setattr(tracing_provider, "_started", False)
    return captured, instrumented


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TRACING_ENABLED", raising=False)
    app = FastAPI()
    assert tracing.init_tracing(app, "svc") is False
    assert tracing.instrument_asgi(app, "svc") is app


def test_on_exports_otlp_with_the_sampler_and_instruments_app_and_httpx(monkeypatch):
    captured, instrumented = _capture(monkeypatch)
    app = FastAPI()
    assert tracing.init_tracing(app, "svc") is True
    provider = captured["provider"]
    assert provider.resource.attributes["service.name"] == "svc"
    assert provider.sampler.get_description().startswith("ParentBased")
    exporter = provider._active_span_processor._span_processors[0].span_exporter
    assert exporter._endpoint == "http://tempo:4318/v1/traces"
    assert instrumented == [(app, {"excluded_urls": "health,metrics", "exclude_spans": ["receive", "send"]}), "httpx", "kafka", "threads", "logging"]
    provider.shutdown()


def test_sampler_keeps_request_traces_and_drops_root_client_spans():
    sampler = tracing.server_rooted_sampler()
    assert sampler.should_sample(None, 1, "GET /x", kind=SpanKind.SERVER).decision == Decision.RECORD_AND_SAMPLE
    assert sampler.should_sample(None, 1, "GET", kind=SpanKind.CLIENT).decision == Decision.DROP
    sampled = SpanContext(1, 2, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED))
    parent = set_span_in_context(NonRecordingSpan(sampled))
    assert sampler.should_sample(parent, 1, "GET", kind=SpanKind.CLIENT).decision == Decision.RECORD_AND_SAMPLE


def test_requests_too_also_instruments_requests(monkeypatch):
    requests_instr = pytest.importorskip("opentelemetry.instrumentation.requests")
    captured, instrumented = _capture(monkeypatch)
    monkeypatch.setattr(requests_instr.RequestsInstrumentor, "instrument", lambda self, **kw: instrumented.append("requests"))
    app = FastAPI()
    assert tracing.init_tracing(app, "svc", requests_too=True) is True
    assert instrumented[1:] == ["httpx", "requests", "kafka", "threads", "logging"]
    captured["provider"].shutdown()


def test_instrument_asgi_wraps_the_app_and_skips_the_agent_card(monkeypatch):
    from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware

    captured, instrumented = _capture(monkeypatch)
    app = FastAPI()
    wrapped = tracing.instrument_asgi(app, "agent")
    assert isinstance(wrapped, OpenTelemetryMiddleware) and wrapped.app is app
    assert wrapped.excluded_urls.url_disabled("http://agent:5200/.well-known/agent.json")
    assert not wrapped.excluded_urls.url_disabled("http://agent:5200/")
    assert instrumented == ["httpx", "kafka", "logging"]
    captured["provider"].shutdown()


def test_a_failing_setup_never_stops_the_service(monkeypatch):
    _capture(monkeypatch)
    monkeypatch.setattr(tracing_provider, "start", lambda name: (_ for _ in ()).throw(RuntimeError("exporter broke")))
    app = FastAPI()
    assert tracing.init_tracing(app, "svc") is False
    assert tracing.instrument_asgi(app, "svc") is app


# ── Kafka: the producer's context travels in the headers, the consumer continues it ──

class _Message:
    def __init__(self, headers=(), value=None, topic="audio-processing-requests"):
        self.headers, self.value, self.topic = list(headers), value, topic


def _memory_tracer(monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=tracing.server_rooted_sampler())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: provider.get_tracer("test"))
    return provider, exporter


def test_kafka_uses_the_aiokafka_instrumentor_when_installed(monkeypatch):
    import sys
    import types

    calls = []
    fake = types.ModuleType("opentelemetry.instrumentation.aiokafka")
    fake.AIOKafkaInstrumentor = type("AIOKafkaInstrumentor", (), {"instrument": lambda self: calls.append("aiokafka")})
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    kafka.instrument_kafka()
    assert calls == ["aiokafka"]
    monkeypatch.setitem(sys.modules, fake.__name__, None)
    kafka.instrument_kafka()                              # not installed: no-op
    assert calls == ["aiokafka"]


def test_the_tracer_provider_is_set_once_per_process(monkeypatch):
    _capture(monkeypatch)
    providers = []
    monkeypatch.setattr(trace, "set_tracer_provider", providers.append)
    tracing_provider.start("a")
    tracing_provider.start("b")
    assert len(providers) == 1 and providers[0].resource.attributes["service.name"] == "a"
    providers[0].shutdown()


@pytest.mark.asyncio
async def test_consume_continues_the_producers_trace_with_the_job_ids(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "true")
    _, exporter = _memory_tracer(monkeypatch)
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    message = _Message([("traceparent", f"00-{trace_id}-b7ad6b7169203331-01".encode())],
                       {"correlation_id": "c1", "payload": {"version_id": "v1", "user_id": "u1"}})

    async def work():
        return trace.get_current_span().get_span_context().trace_id

    assert format(await tracing.consume(message, work()), "032x") == trace_id
    (span,) = exporter.get_finished_spans()
    assert span.kind == SpanKind.CONSUMER and span.name == "process audio-processing-requests"
    assert span.attributes["raptor.correlation_id"] == "c1" and span.attributes["raptor.version_id"] == "v1"
    assert "raptor.user_id" not in span.attributes


@pytest.mark.asyncio
async def test_consume_records_nothing_for_a_message_without_a_trace_and_passes_errors_on(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "true")
    _, exporter = _memory_tracer(monkeypatch)

    async def boom():
        raise ValueError("bad payload")

    with pytest.raises(ValueError):
        await tracing.consume(_Message(value="not a dict"), boom())
    assert exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_consume_with_tracing_off_just_runs_the_work(monkeypatch):
    monkeypatch.delenv("TRACING_ENABLED", raising=False)

    async def work():
        return 42

    assert await tracing.consume(_Message(), work()) == 42



def test_a_workers_sync_api_gets_server_spans_only_when_tracing_is_on(monkeypatch):
    instrumented = []
    monkeypatch.setattr(FastAPIInstrumentor, "instrument_app", lambda app, **kw: instrumented.append((app, kw)))
    app = FastAPI()
    monkeypatch.delenv("TRACING_ENABLED", raising=False)
    assert tracing.instrument_fastapi(app) is False and instrumented == []
    monkeypatch.setenv("TRACING_ENABLED", "true")
    assert tracing.instrument_fastapi(app) is True
    assert instrumented == [(app, {"excluded_urls": "health,metrics", "exclude_spans": ["receive", "send"]})]


def test_a_worker_instruments_its_clients_kafka_and_thread_pools(monkeypatch):
    captured, instrumented = _capture(monkeypatch)
    monkeypatch.setattr(http_clients, "instrument_http_clients", lambda **kw: instrumented.append(("clients", kw)))
    assert tracing.init_worker_tracing("media-worker-x") is True
    assert "provider" in captured
    assert instrumented == [("clients", {"requests": True, "aiohttp": True}), "kafka", "threads", "logging"]


def test_thread_pools_are_skipped_without_the_threading_instrumentor(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation.threading", None)
    thread_pools.instrument_thread_pools()                # not installed: no-op, no ImportError


def test_logs_inside_a_recorded_trace_end_with_its_trace_id(monkeypatch):
    import logging

    monkeypatch.setattr(log_correlation, "_installed", False)
    monkeypatch.setattr(logging, "_logRecordFactory", logging.getLogRecordFactory())  # restored after the test
    provider, _ = _memory_tracer(monkeypatch)
    log_correlation.instrument_logging()
    log_correlation.instrument_logging()                  # idempotent: wrapped once
    make = lambda msg: logging.getLogger("t").makeRecord("t", logging.INFO, __file__, 1, msg, ("x",), None)
    assert make("outside %s").getMessage() == "outside x"
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("GET /x", kind=SpanKind.SERVER) as span:
        record = make("inside %s")
    trace_id = format(span.get_span_context().trace_id, "032x")
    assert record.getMessage() == f"inside x trace_id={trace_id}" and record.trace_id == trace_id
    with tracer.start_as_current_span("GET", kind=SpanKind.CLIENT):   # dropped root span: no id
        assert make("dropped %s").getMessage() == "dropped x"



def test_loguru_messages_get_the_trace_id_too(monkeypatch):
    import sys
    import types

    patchers = []
    fake = types.ModuleType("loguru")
    fake.logger = types.SimpleNamespace(configure=lambda patcher: patchers.append(patcher))
    monkeypatch.setitem(sys.modules, "loguru", fake)
    provider, _ = _memory_tracer(monkeypatch)
    log_correlation._patch_loguru()
    outside = {"message": "outside", "extra": {}}
    patchers[0](outside)
    with provider.get_tracer("t").start_as_current_span("POST /a2a", kind=SpanKind.SERVER) as span:
        inside = {"message": "inside", "extra": {}}
        patchers[0](inside)
    trace_id = format(span.get_span_context().trace_id, "032x")
    assert outside == {"message": "outside", "extra": {"trace_id": ""}}
    assert inside == {"message": f"inside trace_id={trace_id}", "extra": {"trace_id": trace_id}}


def test_exclude_adds_paths_to_the_untraced_ones(monkeypatch):
    captured, instrumented = _capture(monkeypatch)
    app = FastAPI()
    assert tracing.init_tracing(app, "svc", exclude="audio/stream") is True
    assert instrumented[0] == (app, {"excluded_urls": "health,metrics,audio/stream", "exclude_spans": ["receive", "send"]})
    captured["provider"].shutdown()


def test_new_trace_starts_its_own_trace_even_inside_another(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "true")
    provider, exporter = _memory_tracer(monkeypatch)
    outer_tracer = provider.get_tracer("test")
    with outer_tracer.start_as_current_span("WEBSOCKET /audio/stream", kind=SpanKind.SERVER) as outer:
        with tracing.new_trace("voice turn", {"raptor.utterance": 3, "raptor.none": None}) as span:
            assert span.get_span_context().trace_id != outer.get_span_context().trace_id
    turn = next(s for s in exporter.get_finished_spans() if s.name == "voice turn")
    assert turn.kind == SpanKind.SERVER and turn.parent is None
    assert dict(turn.attributes) == {"raptor.utterance": 3}


def test_new_trace_with_tracing_off_does_nothing(monkeypatch):
    monkeypatch.delenv("TRACING_ENABLED", raising=False)
    with tracing.new_trace("voice turn") as span:
        assert span is None
