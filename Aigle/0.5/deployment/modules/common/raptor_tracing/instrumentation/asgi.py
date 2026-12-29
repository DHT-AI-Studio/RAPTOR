"""Plain ASGI apps (the a2a-sdk Starlette agents)."""
from __future__ import annotations

import logging

from .. import config, provider
from . import http_clients, kafka, log_correlation

_logger = logging.getLogger(__name__)


def instrument_asgi(asgi_app, service_name: str):
    """Server spans for a plain ASGI app, plus client spans; returns the app to serve."""
    if not config.enabled():
        return asgi_app
    try:
        from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware

        provider.start(service_name)
        http_clients.instrument_http_clients()
        kafka.instrument_kafka()
        log_correlation.instrument_logging()
        return OpenTelemetryMiddleware(asgi_app, excluded_urls=f"{config.EXCLUDED_URLS},well-known",
                                       exclude_spans=["receive", "send"])
    except Exception:  # tracing must never keep an agent from starting
        _logger.exception("OpenTelemetry tracing failed to start for %s; running without it", service_name)
        return asgi_app
