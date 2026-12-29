"""Client spans and trace propagation for outgoing HTTP: httpx always, requests and aiohttp when asked."""
from __future__ import annotations


def instrument_http_clients(*, requests: bool = False, aiohttp: bool = False) -> None:
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    HTTPXClientInstrumentor().instrument()
    if requests:
        from opentelemetry.instrumentation.requests import RequestsInstrumentor

        RequestsInstrumentor().instrument()
    if aiohttp:
        from opentelemetry.instrumentation.aiohttp_client import (
            AioHttpClientInstrumentor,
        )

        AioHttpClientInstrumentor().instrument()
