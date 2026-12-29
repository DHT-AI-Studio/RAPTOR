# raptor_tracing

Shared OpenTelemetry tracing for the Python modules. Spans go to module 14's Tempo over OTLP/HTTP.
Compose sets `TRACING_ENABLED=true`; when it is unset, every entry point does nothing.
Every entry point that starts tracing also appends ` trace_id=<id>` to log lines written inside a recorded trace.

Each image copies this package with `COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/` and puts
`/opt/raptor-common` on `PYTHONPATH`. Modules import only from the package root.

| Entry point | For |
|---|---|
| `init_tracing(app, service)` | A FastAPI service: server spans, httpx (and `requests_too=True`) client spans, Kafka sends, thread pools where `opentelemetry-instrumentation-threading` is installed; `exclude="a,b"` leaves more paths untraced |
| `instrument_asgi(app, service)` | A plain ASGI app (the a2a agents); returns the app to serve |
| `init_grpc_tracing(service)` | A grpc.aio server: returns the interceptor to put first in its chain (health and reflection untraced), or None when off |
| `init_worker_tracing(service)` | A Kafka worker: requests/httpx/aiohttp clients, Kafka sends, thread pools |
| `instrument_fastapi(app)` | A worker's own FastAPI app (sync endpoints), after `init_worker_tracing` |
| `await consume(message, handling)` | One Kafka message's work, in a `process <topic>` span under the producer's trace |
| `with new_trace(name, attributes)` | Work no incoming request starts (one turn of a long voice session): a new trace |
| `ollama_span_attributes` / `record_ollama_response` | `gen_ai.*` attributes on an Ollama call's span |

## Layout

| File | Responsibility |
|---|---|
| `config.py` | `TRACING_ENABLED`, the OTLP endpoint, URLs never traced |
| `provider.py` | TracerProvider, exporter and the request-rooted sampler, set once per process |
| `propagation.py` | Trace context outside HTTP (Kafka headers) |
| `instrumentation/fastapi.py`, `asgi.py`, `grpc_server.py` | Server spans |
| `instrumentation/http_clients.py` | httpx, requests, aiohttp |
| `instrumentation/kafka.py` | aiokafka producer spans and `consume()` |
| `instrumentation/thread_pools.py` | Context into `run_in_executor` / `ThreadPoolExecutor` |
| `instrumentation/log_correlation.py` | ` trace_id=<id>` at the end of log lines written inside a recorded trace (stdlib and loguru) |
| `integrations/ollama.py` | Ollama span attributes |
| `worker.py` | `init_worker_tracing` |
| `spans.py` | `new_trace` |

## Adding an instrumentation (Redis, gRPC, SQLAlchemy, ...)

1. Add `instrumentation/<library>.py` with an `instrument_<library>()` that imports the OTel instrumentor inside the
   function, so a module without that package still imports this one.
2. Call it from the entry points that need it, through the module (`<library>.instrument_<library>()`), so tests can
   patch it.
3. Add the instrumentor package to each module's `requirements.txt` that uses it, pinned to the same OTel release.
4. Tests live in `23-guardrail-service/tests/unit/test_tracing.py`.
