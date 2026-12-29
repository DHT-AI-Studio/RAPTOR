"""Readiness checks for GET /health/ready (BF05-24 / VIE01-449).

Liveness (`/health`, `/health/live`) answers "is this process up" and does no I/O. Readiness answers
"can this gateway do its job right now": login and token checks need Keycloak, rate limits and the
processing cache need Redis, uploads need the Kafka producer. Each check runs in parallel under its
own short timeout so a probe stays bounded, and the result is cached for a few seconds so a probe
loop can't hammer Keycloak.

The response carries only ok/down per dependency. Why one is down (an exception, a hostname) is
logged at WARNING and never returned, because the endpoint is unauthenticated.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI

from app.core.config import Settings

_logger = logging.getLogger(__name__)

CHECK_TIMEOUT_S = 2.0
CACHE_TTL_S = 5.0
DEPENDENCIES = ("keycloak", "redis", "kafka")

_cache: dict[int, tuple[float, dict[str, str]]] = {}


async def _check_redis(app: FastAPI, settings: Settings) -> None:
    await app.state.redis_client.ping()


async def _check_keycloak(app: FastAPI, settings: Settings) -> None:
    # The realm's discovery document: served by Keycloak itself and needs no credentials, and the
    # same internal URL and realm the JWT code uses to fetch the signing keys.
    url = f"{settings.keycloak_url.rstrip('/')}/realms/{settings.keycloak_realm}/.well-known/openid-configuration"
    response = await app.state.http_client.get(url, timeout=CHECK_TIMEOUT_S)
    response.raise_for_status()


async def _check_kafka(app: FastAPI, settings: Settings) -> None:
    # `kafka_started` is set by lifespan() only when the producer's start() succeeded; without it
    # every upload would fail even if the brokers answer now. The metadata call then proves the
    # brokers are still reachable (it raises KafkaError when none answers).
    if not getattr(app.state, "kafka_started", False):
        raise RuntimeError("Kafka producer did not start")
    await app.state.kafka_producer.client.fetch_all_metadata()


_CHECKS: dict[str, Callable[[FastAPI, Settings], Awaitable[None]]] = {
    "keycloak": _check_keycloak,
    "redis": _check_redis,
    "kafka": _check_kafka,
}


async def _run(name: str, app: FastAPI, settings: Settings) -> tuple[str, str]:
    try:
        await asyncio.wait_for(_CHECKS[name](app, settings), timeout=CHECK_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 -- any failure means "down"; the reason is logged, not returned
        _logger.warning("Readiness check failed: %s: %s: %s", name, type(exc).__name__, exc)
        return name, "down"
    return name, "ok"


async def check_readiness(app: FastAPI, settings: Settings) -> dict[str, str]:
    """{"keycloak": "ok"|"down", "redis": ..., "kafka": ...}, cached for CACHE_TTL_S per app."""
    now = time.monotonic()
    cached = _cache.get(id(app))
    if cached is not None and now - cached[0] < CACHE_TTL_S:
        return dict(cached[1])
    results = dict(await asyncio.gather(*(_run(name, app, settings) for name in DEPENDENCIES)))
    _cache[id(app)] = (time.monotonic(), results)
    return dict(results)


def clear_cache() -> None:
    """For tests: forget cached readiness results."""
    _cache.clear()
