"""Kafka workers (the 08 media-worker image): no server of their own, so no server spans."""
from __future__ import annotations

import logging

from . import config, provider
from .instrumentation import http_clients, kafka, log_correlation, thread_pools

_logger = logging.getLogger(__name__)


def init_worker_tracing(service_name: str) -> bool:
    """httpx/requests/aiohttp client spans, Kafka propagation, context into thread pools, trace ids in logs."""
    if not config.enabled():
        return False
    try:
        provider.start(service_name)
        http_clients.instrument_http_clients(requests=True, aiohttp=True)
        kafka.instrument_kafka()
        thread_pools.instrument_thread_pools()
        log_correlation.instrument_logging()
    except Exception:  # tracing must never keep a worker from starting
        _logger.exception("OpenTelemetry tracing failed to start for %s; running without it", service_name)
        return False
    return True
