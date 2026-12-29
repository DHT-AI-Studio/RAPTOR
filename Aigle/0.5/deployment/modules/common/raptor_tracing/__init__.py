"""Shared OpenTelemetry tracing to module 14's Tempo (OTLP/HTTP); compose turns it on, unset TRACING_ENABLED means off.

Entry points: init_tracing (FastAPI service), instrument_asgi (plain ASGI app), init_grpc_tracing (grpc.aio server),
init_worker_tracing (Kafka worker), instrument_fastapi (a worker's own FastAPI app), consume (one Kafka message's work),
new_trace (work no request starts).
"""
from .config import DEFAULT_ENDPOINT, EXCLUDED_URLS, enabled
from .instrumentation.asgi import instrument_asgi
from .instrumentation.fastapi import init_tracing, instrument_fastapi
from .instrumentation.grpc_server import init_grpc_tracing
from .instrumentation.kafka import consume
from .integrations.ollama import (
    OLLAMA_DURATIONS,
    ollama_span_attributes,
    record_ollama_response,
)
from .provider import server_rooted_sampler
from .spans import new_trace
from .worker import init_worker_tracing

__all__ = [
    "DEFAULT_ENDPOINT", "EXCLUDED_URLS", "OLLAMA_DURATIONS", "consume", "enabled", "init_grpc_tracing", "init_tracing",
    "init_worker_tracing", "instrument_asgi", "instrument_fastapi", "new_trace", "ollama_span_attributes",
    "record_ollama_response", "server_rooted_sampler",
]
