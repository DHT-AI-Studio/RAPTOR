"""grpc.aio servers: a server span per RPC, plus client spans and Kafka propagation."""
from __future__ import annotations

import logging

from .. import config, provider
from . import http_clients, kafka, log_correlation, thread_pools

_logger = logging.getLogger(__name__)

UNTRACED_SERVICES = ("grpc.health.v1.Health", "grpc.reflection.")


def server_interceptor(tracer_provider=None):
    """A span per RPC, health checks and reflection left out."""
    from opentelemetry.instrumentation.grpc import aio_server_interceptor, filters

    skip = filters.any_of(*(filters.service_prefix(s) for s in UNTRACED_SERVICES))
    return aio_server_interceptor(tracer_provider=tracer_provider, filter_=filters.negate(skip))


def init_grpc_tracing(service_name: str):
    """The server interceptor to put first in a grpc.aio server's chain, or None when tracing is off."""
    if not config.enabled():
        return None
    try:
        provider.start(service_name)
        interceptor = server_interceptor()
        http_clients.instrument_http_clients()
        kafka.instrument_kafka()
        thread_pools.instrument_thread_pools()
        log_correlation.instrument_logging()
    except Exception:  # tracing must never keep a service from starting
        _logger.exception("OpenTelemetry tracing failed to start for %s; running without it", service_name)
        return None
    return interceptor
