"""Chat Service — FastAPI application entry point."""
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from raptor_tracing import init_tracing
from redis.asyncio import Redis

from .core.config import cors_origins, settings
from .routers.chat import router as chat_router
from .services import service_identity

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


async def _start_service_identity() -> asyncio.Task | None:
    """Create this service's Keycloak client (svc-15-chat) through raptor-keycloak-api so LLM calls to
    module 23 can carry a service token. One quick attempt; if keycloak-api isn't up yet, keep retrying
    in the background (returned task). Fail-open: never blocks or fails startup."""
    if not service_identity.has_admin_credentials():
        logger.info("[service-identity] PERMANENT_MASTER_ADMIN_USER / PERMANENT_ADMIN_PASSWORD not set: "
                    "not creating %s; calls to module 23 carry %s", service_identity.client_id(),
                    "the configured secret" if service_identity.client_secret() else "no credentials")
        return None
    if await service_identity.ensure_client(attempts=1, delay=0.0):
        return None
    return asyncio.create_task(service_identity.ensure_client())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Chat service starting up...")
    logger.info(f"LLM base URL: {settings.LLM_BASE_URL}")
    logger.info(f"Hybrid search URL: {settings.HYBRID_SEARCH_URL}")

    app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(settings.REQUEST_TIMEOUT),
        limits=httpx.Limits(
            max_connections=settings.MAX_CONNECTIONS,
            max_keepalive_connections=settings.MAX_KEEPALIVE_CONNECTIONS,
        ),
    )

    redis_kwargs: dict = {
        "host": settings.REDIS_HOST,
        "port": settings.REDIS_PORT,
        "db": settings.REDIS_DB,
        "decode_responses": True,
    }
    if settings.REDIS_PASSWORD:
        redis_kwargs["password"] = settings.REDIS_PASSWORD

    app.state.redis_client = Redis(**redis_kwargs)

    logger.info("Chat service started successfully")
    _guardrail_url = os.getenv("GUARDRAIL_URL", "").strip()
    if _guardrail_url:
        try:
            import redis.asyncio as _aioredis
            _redis_kwargs: dict = {
                "host": settings.REDIS_HOST,
                "port": settings.REDIS_PORT,
                "db":   settings.REDIS_DB,
                "decode_responses": True,
            }
            if settings.REDIS_PASSWORD:
                _redis_kwargs["password"] = settings.REDIS_PASSWORD
            _reg_redis = _aioredis.Redis(**_redis_kwargs)
            await _reg_redis.set("guardrail:integration:module_15_proxy", "1")
            await _reg_redis.aclose()
        except Exception as exc:  # noqa: BLE001 — fail-open
            logging.getLogger(__name__).warning(
                "[GB-22] guardrail startup registration failed (screened=false): %s", exc
            )
    identity_retry = await _start_service_identity()
    try:
        yield
    finally:
        if identity_retry is not None and not identity_retry.done():
            identity_retry.cancel()
        await app.state.http_client.aclose()
        await app.state.redis_client.close()
        logger.info("Chat service shutdown complete")


app = FastAPI(
    title="Chat Service",
    description="RAG chat service with LangGraph, hybrid search, and Redis memory",
    version="0.5.1",
    lifespan=lifespan,
)
Instrumentator(
    should_instrument_requests_inprogress=True,
    inprogress_labels=True,
).instrument(app).expose(app)
init_tracing(app, "chat-service")

def configure_cors(target: FastAPI, raw_origins: str) -> list[str]:
    """BF05-27 (27-3): allow cross-origin browser calls only from the listed origins.

    No list, no CORS middleware at all: the service answers same-origin and server-to-server
    callers (the gateway, scripts) and sends no CORS headers. Credentials are only ever allowed
    for a listed origin; "*" is never accepted (see cors_origins). Returns the origins in effect."""
    origins = cors_origins(raw_origins)
    if origins:
        target.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    logger.info("CORS: %s", ", ".join(origins) if origins else "no cross-origin access (CORS_ALLOW_ORIGINS is empty)")
    return origins


configure_cors(app, settings.CORS_ALLOW_ORIGINS)

app.include_router(chat_router, prefix="/api/v1")


@app.get("/", tags=["Root"])
def root():
    return {"service": "chat-service", "version": "0.5.1", "status": "running"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "service": "chat-service"}
