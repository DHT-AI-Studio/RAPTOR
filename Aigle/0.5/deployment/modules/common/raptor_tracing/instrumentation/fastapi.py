"""FastAPI services: server spans for the app plus client spans and Kafka propagation."""
from __future__ import annotations

import logging

from .. import config, provider
from . import http_clients, kafka, log_correlation, thread_pools

_logger = logging.getLogger(__name__)


def _instrument_app(app, exclude: str = "") -> None:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    excluded = f"{config.EXCLUDED_URLS},{exclude}" if exclude else config.EXCLUDED_URLS
    FastAPIInstrumentor.instrument_app(app, excluded_urls=excluded, exclude_spans=["receive", "send"])


def init_tracing(app, service_name: str, *, requests_too: bool = False, exclude: str = "") -> bool:
    """Server spans for `app` (minus the comma-separated `exclude` paths), httpx (and `requests`) client spans; True if on."""
    if not config.enabled():
        return False
    try:
        provider.start(service_name)
        _instrument_app(app, exclude)
        http_clients.instrument_http_clients(requests=requests_too)
        kafka.instrument_kafka()
        thread_pools.instrument_thread_pools()
        log_correlation.instrument_logging()
    except Exception:  # tracing must never keep a service from starting
        _logger.exception("OpenTelemetry tracing failed to start for %s; running without it", service_name)
        return False
    return True


def instrument_fastapi(app) -> bool:
    """Server spans for a worker's own FastAPI app (its sync endpoints); tracing is started by init_worker_tracing."""
    if not config.enabled():
        return False
    try:
        _instrument_app(app)
    except Exception:  # tracing must never keep a worker from starting
        _logger.exception("OpenTelemetry tracing failed to instrument %s; running without it", app.title)
        return False
    return True
