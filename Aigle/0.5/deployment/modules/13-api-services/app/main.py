"""FastAPI application entry point for the API gateway."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from aiokafka import AIOKafkaProducer
from aiokafka.errors import KafkaError
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import (
    get_redoc_html,
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
)
from fastapi.staticfiles import StaticFiles
from prometheus_client import start_http_server
from prometheus_fastapi_instrumentator import Instrumentator
from raptor_tracing import init_tracing
from redis.asyncio import Redis  # type: ignore[import]
from redis.asyncio.retry import Retry  # type: ignore[import]
from redis.backoff import ExponentialBackoff  # type: ignore[import]
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, RedirectResponse

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.health import check_readiness
from app.core.openapi_errors import install_auth_error_responses
from app.core.problem import (
    from_http_exception_detail,
    problem_response,
    request_id,
    upstream_problem,
    upstream_unreachable,
)
from app.core.security import close_uma_client
from app.middlewares.audit_middleware import AuditMiddleware
from app.middlewares.guardrail import (
    GuardrailMiddleware,
    warn_on_unknown_configured_routes,
)
from app.middlewares.ingress_header_strip import IngressHeaderStripMiddleware
from app.middlewares.legacy_api_alias import LegacyApiAliasMiddleware
from app.middlewares.logging import RequestLoggingMiddleware
from app.middlewares.maintenance_mode import MaintenanceModeMiddleware
from app.middlewares.processing_restriction import ProcessingRestrictionMiddleware
from app.routers.agent_protocol import router as agent_protocol_router
from app.routers.agent_protocol import well_known_router
from app.routers.aiml_life_cycle import router as aiml_router
from app.routers.asset import router as asset_router
from app.routers.audio import router as audio_router
from app.routers.benchmark import router as benchmark_proxy_router
from app.routers.chat import router as chat_router
from app.routers.compliance import router as compliance_router
from app.routers.docagent import router as docagent_router
from app.routers.gdpr import public_router as gdpr_public_router
from app.routers.gdpr import router as gdpr_router
from app.routers.guardrail import router as guardrail_proxy_router
from app.routers.identity import router as identity_router
from app.routers.inference import router as inference_router
from app.routers.maintenance import router as maintenance_router
from app.routers.mcp import mcp_well_known_router
from app.routers.mcp import router as mcp_router
from app.routers.media_sync import router as media_sync_router
from app.routers.memory import router as memory_router
from app.routers.moderation import router as moderation_router
from app.routers.personal_db import router as personal_db_router
from app.routers.processing import router as processing_router
from app.routers.search import router as search_router
from app.routers.sso import router as sso
from app.routers.temporal import router as temporal_router
from app.routers.training import router as training_proxy_router
from app.routers.video_search import router as video_search_router
from app.services import service_identity


def configure_logging(settings: Settings) -> None:
    """Configure application-wide logging: one format, UTC timestamps, everything on stdout.

    BF05-27 (27-7): the container runtime collects stdout, so there is no log file; the
    timestamps are UTC ("Z"), not a fixed UTC+8, so logs from every host line up."""

    class UTCFormatter(logging.Formatter):
        def formatTime(self, record, datefmt=None):
            dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
            if datefmt:
                return dt.strftime(datefmt)
            return dt.isoformat()

    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.root.handlers = []

    console_formatter = UTCFormatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%SZ",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)

    logging.root.addHandler(console_handler)
    logging.root.setLevel(log_level)

    for logger_name in ["uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"]:
        logger = logging.getLogger(logger_name)
        logger.handlers = [console_handler]
        logger.setLevel(log_level)
        logger.propagate = False

    # GUARDRAIL_LOG_LEVEL: the same opt-in switch modules 07 and 23 use, scoped to the
    # guardrail middleware and the service identity (why module 23 said 401).
    guardrail_level = getattr(logging, settings.guardrail_log_level.strip().upper(), None)
    if isinstance(guardrail_level, int):
        for logger_name in ("app.middlewares.guardrail", "app.services.service_identity"):
            logging.getLogger(logger_name).setLevel(guardrail_level)


async def _start_service_identity(settings: Settings) -> asyncio.Task | None:
    """CF-3 / GRD-X2: create this gateway's Keycloak client (svc-13-api-gateway) through
    raptor-keycloak-api so calls to module 23 can carry a service token. One quick attempt;
    if keycloak-api isn't up yet, keep retrying in the background (returned task). Fail-open."""
    if not service_identity.has_admin_credentials(settings):
        logging.getLogger(__name__).info(
            "[service-identity] PERMANENT_MASTER_ADMIN_USER / PERMANENT_ADMIN_PASSWORD not set: "
            "not creating %s; calls to module 23 carry %s", service_identity.client_id(settings),
            "the configured secret" if service_identity.client_secret(settings) else "no credentials")
        return None
    if await service_identity.ensure_client(settings, attempts=1, delay=0.0):
        return None
    return asyncio.create_task(service_identity.ensure_client(settings))


def _start_metrics_server(settings: Settings):
    """BF05-10: serve Prometheus /metrics on an internal listener, not on the public API port.

    Port 8012 is published to the host, so /metrics there exposed the Python version, memory,
    start time and per-route traffic to anyone. This listener (GATEWAY_METRICS_PORT, default 9012)
    is deliberately not published by docker-compose.yml: only containers on the raptor network,
    i.e. Prometheus (module 14), can reach it. It serves the same default registry the
    Instrumentator records into. Returns the server, or None when disabled (port 0) or when the
    port is taken -- metrics are never a reason for the gateway not to start."""
    log = logging.getLogger(__name__)
    if not settings.metrics_port:
        log.info("[metrics] internal listener disabled (GATEWAY_METRICS_PORT=0)")
        return None
    try:
        server, _thread = start_http_server(settings.metrics_port, addr=settings.metrics_bind)
    except OSError as exc:
        log.warning("[metrics] could not listen on %s:%s: %s", settings.metrics_bind, settings.metrics_port, exc)
        return None
    log.info("[metrics] serving /metrics on %s:%s (internal only, not on the API port)",
             settings.metrics_bind, settings.metrics_port)
    return server


def _stop_metrics_server(server) -> None:
    if server is not None:
        server.shutdown()
        server.server_close()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown events."""
    settings = get_settings()
    configure_logging(settings)

    timeout = httpx.Timeout(settings.request_timeout)
    limits = httpx.Limits(
        max_connections=settings.max_connections,
        max_keepalive_connections=settings.max_keepalive_connections,
    )
    client = httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        follow_redirects=False,
    )

    kafka_producer = AIOKafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode('utf-8')
    )
    # BF05-24: the gateway still starts without Kafka, but /health/ready reports it (503) instead
    # of the failure being only a log line while uploads are down.
    kafka_started = False
    try:
        await asyncio.wait_for(kafka_producer.start(), timeout=10.0)
        kafka_started = True
    except (KafkaError, asyncio.TimeoutError) as exc:
        logging.getLogger(__name__).warning("Kafka producer failed to start: %s", exc)

    # 構建 Redis 參數字典，只包含非 None 的值
    redis_kwargs = {
        "host": settings.redis_host,
        "port": settings.redis_port,
        "db": settings.redis_db,
        "decode_responses": True,
        # a pooled connection Redis closed (its restart, a restore) failed the next request: an idle
        # connection is PINGed before reuse and reconnected when that fails. Commands themselves are
        # not retried -- one may have reached Redis (an INCR counted twice)
        "health_check_interval": 2,
        "retry": Retry(ExponentialBackoff(cap=1.0), 3),
    }
    if settings.redis_password is not None:
        redis_kwargs["password"] = settings.redis_password

    redis_client = Redis(**redis_kwargs)

    app.state.settings = settings
    app.state.http_client = client
    app.state.kafka_producer = kafka_producer
    app.state.kafka_started = kafka_started
    app.state.redis_client = redis_client

    _logger = logging.getLogger(__name__)
    _logger.info(
        "Gateway startup complete",
        extra={
            "max_connections": settings.max_connections,
            "max_keepalive_connections": settings.max_keepalive_connections,
            "batch_upload_concurrency": settings.batch_upload_concurrency,
        }
    )
    if not settings.public_url.strip():
        # BF05-12: the discovery documents then echo whatever Host the client sent.
        _logger.warning("GATEWAY_PUBLIC_URL is not set: MCP OAuth metadata and A2A agent cards use "
                        "each request's own base URL. Set it to the public https address in production.")
    identity_retry = await _start_service_identity(settings)
    metrics_server = _start_metrics_server(settings)
    if settings.guardrail_url and getattr(settings, "gr_enabled", False):
        try:
            await redis_client.set("guardrail:integration:gateway_middleware", "1")
            # BF05-14: MCP tool calls (module 27) reach the platform only through this gateway's
            # guarded routes with the caller's JWT, so these checks are what screens them --
            # registered here, not by module 18 (an intent classifier that runs no tool calls).
            await redis_client.set("guardrail:integration:mcp_tool_calls", "1")
        except Exception as exc:  # noqa: BLE001 — fail-open
            _logger.warning(
                "[GB-22] guardrail startup registration failed (screened=false): %s", exc
            )
    try:
        yield
    finally:
        if identity_retry is not None and not identity_retry.done():
            identity_retry.cancel()
        await client.aclose()
        await close_uma_client()
        await kafka_producer.stop()
        await redis_client.close()
        _stop_metrics_server(metrics_server)
        _logger.info("Gateway shutdown complete")


_v = get_settings().api_version


def require_internal_token(x_internal_token: str | None = Header(None, alias="X-Internal-Token")) -> None:
    """Gate for /admin/maintenance/* -- same trust pattern as Module 33's
    own admin router (legal holds), not reachable from outside the raptor
    network.

    BF05-6 / VIE01-431: 404 unless maintenance is turned on; then fails closed
    on an empty configured secret or an empty supplied token (the old `!=`
    let an empty header match an empty secret), and compares in constant time."""
    settings = get_settings()
    if not settings.maintenance_enabled:
        raise HTTPException(status_code=404, detail="Not Found")
    expected = settings.internal_admin_token
    if not expected or not x_internal_token or not hmac.compare_digest(
        x_internal_token.encode(), expected.encode()
    ):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Internal-Token")


# BF05-27 (27-1): /docs and /redoc are served below from files shipped in the image
# (app/static/docs), not from a CDN, so they work offline and run pinned code.
app = FastAPI(title="RAPTOR API", version=f"v{_v}", lifespan=lifespan, docs_url=None, redoc_url=None)
# BF05-10: instrument only. No .expose(app): /metrics must not be served on the public API port
# (8012, published to the host). lifespan() serves it on the internal GATEWAY_METRICS_PORT instead.
Instrumentator(
    should_instrument_requests_inprogress=True,
    inprogress_labels=True,
).instrument(
    app,
    # Default (0.1, 0.5, 1) tops out at 1s, so every sample from a slow endpoint
    # (a2a/query: real p95 ~15-30s, worse under load) lands in the +Inf bucket and
    # histogram_quantile() has nothing to interpolate from -- confirmed live
    # 2026-12-14. Extended past this file's own longest proxy timeouts (300s in
    # media_sync.py, 180s in temporal_ingest.py) so even those still resolve to
    # a real bucket, not another ceiling.
    latency_lowr_buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 90, 120, 180, 300),
)
init_tracing(app, "api-gateway")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

# Starlette's add_middleware() makes the *last* call the *outermost* layer (it
# runs first on the way in) — so registration order below is innermost-first,
# the reverse of the actual request-processing order. Actual order (outer to
# inner): IngressHeaderStrip -> SlowAPI -> RequestLogging -> LegacyApiAlias ->
# MaintenanceMode -> Audit -> ProcessingRestriction -> Guardrail -> router.
# (A prior version of this file added them in request-processing order under
# the mistaken assumption that add_middleware() appends outermost-last; that
# put GuardrailMiddleware outside LegacyApiAliasMiddleware, so it only ever
# matched the canonical /api/{v}/* path and silently skipped every
# /api/0.3/{chat,a2a}/* request — confirmed via a live probe: /guard/check/input
# was called for /api/0.4/chat/completions, the canonical path at the time, but
# never for the identical request against /api/0.3/chat/completions. Today the
# same mistake would skip both legacy versions, /api/0.3 and /api/0.4.)
#
# Guardrail *output* intercept (V04-10) for chat/completions, a2a/query and
# chat/chat — must end up innermost, after LegacyApiAliasMiddleware's rewrite,
# so it sees the canonical path and covers the legacy /api/0.3 and /api/0.4
# {chat,a2a}/* paths for free.
# GR_ENABLED=true (default) actually runs the check; =false short-circuits to a
# single boolean check instead. Added first so later add_middleware() calls
# wrap *outside* it. Every route's *input* check (these three plus every GB-19
# / VIE01-379 route in settings.guardrail_routes: search, video_search,
# memory's multimedia search, docagent qa) is a FastAPI dependency instead,
# chained after get_current_user — see app/middlewares/guardrail.py's module
# docstring for why a BaseHTTPMiddleware like this one can't guarantee that
# ordering on its own.
app.add_middleware(GuardrailMiddleware)
# PRIV-X3 / VIE01-357: 451 on writes while the caller's Keycloak attribute
# gdpr_processing_restricted is true -- inside LegacyApiAliasMiddleware, so
# legacy /api/0.3/* and /api/0.4/* writes are covered too, and outside Guardrail, so a refused
# write is never sent for a guardrail check.
app.add_middleware(ProcessingRestrictionMiddleware)
# GD-7 / VIE01-252 data access audit log -- inside LegacyApiAliasMiddleware
# (added below) so it, too, only ever sees canonical /api/{v}/* paths, and
# outside Guardrail so a request Guardrail blocks (422) is never recorded as
# a data access. Records are written from a background task: no added latency.
app.add_middleware(AuditMiddleware)
# VIE01-369 write-freeze: only /asset and /memory (04/26) -- outside Audit,
# so a 503'd write during a backup window is never logged as a data
# access, and inside LegacyApiAliasMiddleware (added below) so it sees the
# canonical path, same reason ProcessingRestriction above needs that too.
# Routes that never write to 04/26 (chat/training/gdpr/...) are deliberately
# left unfrozen -- 01's backup has no reason to block writes it was never
# protecting. Known gap: three routes outside these two groups do write to 04
# and are not frozen -- see app/middlewares/maintenance_mode.py's docstring.
app.add_middleware(MaintenanceModeMiddleware)
# Legacy-version compatibility alias (BF05-27 / 27-6): /api/0.3/{sso,chat,search,asset,
# processing,a2a}/* and every group under /api/0.4/* —
# rewrites to the canonical /api/{_v}/* path before routing, then tags the
# response Deprecation: true + Link: rel="successor-version". Must run before
# GuardrailMiddleware (added above) and after RequestLogging/SlowAPI (added
# below), so those still see/log the original legacy request path while
# Guardrail sees the rewritten one.
app.add_middleware(LegacyApiAliasMiddleware, canonical_prefix=f"/api/{_v}/")
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(SlowAPIMiddleware)
# CF-3 / VIE01-233: drop client-supplied X-User-ID / X-Branch-ID / X-Internal /
# X-A2A-Internal / X-Internal-Token before anything else runs -- added last so
# it is outermost, ahead of the legacy alias and every proxy router; identity
# downstream then only comes from the JWT. Keeps X-Internal-Token on
# /admin/maintenance/* (Module 01's freeze script; checked by
# require_internal_token).
app.add_middleware(IngressHeaderStripMiddleware)

# /.well-known/agent.json and /.well-known/agent-card — root-level (A2A spec)
app.include_router(well_known_router)

# /.well-known/oauth-protected-resource — root-level (RFC 9728), MCP OAuth
# discovery. See docs/MCP_OAUTH_REQUIREMENTS.md.
app.include_router(mcp_well_known_router)

# SSO login — no auth required
app.include_router(sso, prefix=f"/api/{_v}/sso")

# Protected routers — JWT verified + permission checked via module 06 /auth/permission
app.include_router(inference_router, prefix=f"/api/{_v}/inference")
# RA-7 / VIE01-300: Module 34 real-time audio proxy — POST /session/token (JWT + UMA via
# get_current_user) and WS /stream (pre-Upgrade Redis ticket check, rt:ws_ticket:{token}).
app.include_router(audio_router, prefix=f"/api/{_v}/audio")
# dependencies=[Depends(get_current_user)] is set at the router-mount level (not just
# per-route) so any future route added to these files is denied-by-default: auth runs
# before the handler body even for routes that forget to declare it themselves.
app.include_router(search_router, prefix=f"/api/{_v}/search", dependencies=[Depends(get_current_user)])
app.include_router(video_search_router, prefix=f"/api/{_v}/search/video_search", dependencies=[Depends(get_current_user)])
app.include_router(asset_router, prefix=f"/api/{_v}/asset", dependencies=[Depends(get_current_user)])
app.include_router(processing_router, prefix=f"/api/{_v}/processing", dependencies=[Depends(get_current_user)])
app.include_router(chat_router, prefix=f"/api/{_v}/chat", dependencies=[Depends(get_current_user)])
app.include_router(training_proxy_router, prefix=f"/api/{_v}/training", dependencies=[Depends(get_current_user)])
app.include_router(benchmark_proxy_router, prefix=f"/api/{_v}/benchmark", dependencies=[Depends(get_current_user)])
app.include_router(guardrail_proxy_router, prefix=f"/api/{_v}/guardrail", dependencies=[Depends(get_current_user)])
# CM-5 / VIE01-408: moderation-admin role check is per-route inside moderation.py
# (not every route here needs it the same way GDPR's self vs. admin routes differ),
# but every route still needs a verified JWT first -- same router-mount pattern as gdpr_router.
app.include_router(moderation_router, prefix=f"/api/{_v}/moderation", dependencies=[Depends(get_current_user)])
# CM-7 / VIE01-410: compliance-auditor role check is inside compliance.py.
app.include_router(compliance_router, prefix=f"/api/{_v}/compliance", dependencies=[Depends(get_current_user)])
app.include_router(aiml_router, prefix=f"/api/{_v}/aiml", dependencies=[Depends(get_current_user)])
app.include_router(media_sync_router, prefix=f"/api/{_v}/sync", dependencies=[Depends(get_current_user)])
app.include_router(agent_protocol_router, prefix=f"/api/{_v}/a2a", dependencies=[Depends(get_current_user)])
app.include_router(memory_router, prefix=f"/api/{_v}/memory", dependencies=[Depends(get_current_user)])
app.include_router(personal_db_router, prefix=f"/api/{_v}/personal-db",
                   dependencies=[Depends(get_current_user)])
app.include_router(identity_router, prefix=f"/api/{_v}/identity", dependencies=[Depends(get_current_user)])
app.include_router(temporal_router, prefix=f"/api/{_v}/temporal", dependencies=[Depends(get_current_user)])
app.include_router(gdpr_router, prefix=f"/api/{_v}/gdpr", dependencies=[Depends(get_current_user)])
# GET .../jobs/{job_id} deliberately has no JWT dependency -- see gdpr.py's
# public_router docstring for why (self-erasure kills the submitter's own
# session before the job finishes; the job_id itself is the access control).
app.include_router(gdpr_public_router, prefix=f"/api/{_v}/gdpr")

# MCP proxy — no gateway-level JWT gate; the MCP server extracts and forwards
# the bearer token itself (see app/routers/mcp.py docstring)
app.include_router(mcp_router, prefix=f"/api/{_v}/mcp")

app.include_router(docagent_router, prefix=f"/api/{_v}/docagent", dependencies=[Depends(get_current_user)])

# VIE01-369: internal-only, not under /api/{v} -- same convention as
# Module 33's own /admin/legal-hold router, X-Internal-Token gated, no
# end-user auth involved.
app.include_router(maintenance_router, dependencies=[Depends(require_internal_token)])

# Every @guardrail_route(...) (and docagent.py's own dependency) has registered itself
# by now -- flag any settings.guardrail_routes entry none of them actually claimed.
warn_on_unknown_configured_routes()

# BF05-25 / VIE01-450: the generated document lists 401/403 on the operations that can answer them.
install_auth_error_responses(app)


# BF05-27 (27-1): the interactive docs come from files in the image, not from a CDN (FastAPI's
# default loads swagger-ui-dist@5 and redoc@2 from cdn.jsdelivr.net, a favicon from
# fastapi.tiangolo.com and ReDoc's fonts from Google). Versions and hashes: app/static/docs/VENDOR.md.
# Public like the default /docs was; the OpenAPI document itself is unchanged.
_DOCS_ASSETS_PATH = "/docs-assets"
_DOCS_ASSETS_DIR = Path(__file__).parent / "static" / "docs"
app.mount(_DOCS_ASSETS_PATH, StaticFiles(directory=_DOCS_ASSETS_DIR), name="docs-assets")


def _docs_asset(request: Request, name: str) -> str:
    return f"{request.scope.get('root_path', '')}{_DOCS_ASSETS_PATH}/{name}"


@app.get("/docs", include_in_schema=False)
async def swagger_ui(request: Request):
    root_path = request.scope.get("root_path", "")
    return get_swagger_ui_html(
        openapi_url=f"{root_path}{app.openapi_url}",
        title=f"{app.title} - Swagger UI",
        oauth2_redirect_url=f"{root_path}/docs/oauth2-redirect",
        swagger_js_url=_docs_asset(request, "swagger-ui-bundle.js"),
        swagger_css_url=_docs_asset(request, "swagger-ui.css"),
        swagger_favicon_url=_docs_asset(request, "favicon.svg"),
    )


@app.get("/docs/oauth2-redirect", include_in_schema=False)
async def swagger_ui_oauth2_redirect():
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/redoc", include_in_schema=False)
async def redoc(request: Request):
    root_path = request.scope.get("root_path", "")
    return get_redoc_html(
        openapi_url=f"{root_path}{app.openapi_url}",
        title=f"{app.title} - ReDoc",
        redoc_js_url=_docs_asset(request, "redoc.standalone.js"),
        redoc_favicon_url=_docs_asset(request, "favicon.svg"),
        with_google_fonts=False,
    )


# BF05-24 / VIE01-449: liveness and readiness are separate.
#   liveness  (/health, /health/live, /api/{v}/health, /api/{v}/health/live): is the process up --
#             cheap, no I/O, always 200 while the event loop answers. /health and /api/{v}/health
#             keep their original body and mean the same thing as /live.
#   readiness (/health/ready, /api/{v}/health/ready): can it do its job -- Keycloak, Redis and
#             Kafka (app/core/health.py); 503 with the failing dependencies when any is down.
@app.get("/", tags=["root"], status_code=status.HTTP_307_TEMPORARY_REDIRECT,
         response_class=RedirectResponse, summary="Redirect to the API docs",
         responses={307: {"description": "Redirects to /docs (Swagger UI). Not a probe: use "
                                         "/health/live for liveness and /health/ready for readiness.",
                          "headers": {"Location": {"description": "/docs", "schema": {"type": "string"}}}}})
def root():
    """Browsers that open the gateway's base URL land on the API docs."""
    return RedirectResponse(url="/docs", status_code=status.HTTP_307_TEMPORARY_REDIRECT)


_BUILD_FIELDS = ("git_sha", "git_describe", "build_time")


@app.get("/health", tags=["health"], summary="Liveness probe (same as /health/live)")
@app.get(f"/api/{_v}/health", tags=["health"], summary="Liveness probe (same as /health/live)")
def healthcheck() -> dict[str, str]:
    """Liveness: the process is up. Does no I/O, so it stays 200 even when a dependency is down;
    use /health/ready for that. git_sha, git_describe and build_time identify the build."""
    return {"version": _v, "status": "ok", **{k: os.environ.get(f"RAPTOR_{k.upper()}", "unknown") for k in _BUILD_FIELDS}}


@app.get("/health/live", tags=["health"], summary="Liveness probe")
@app.get(f"/api/{_v}/health/live", tags=["health"], summary="Liveness probe")
def liveness() -> dict[str, str]:
    """Liveness: the process is up. Does no I/O, so it never reflects a dependency."""
    return {"version": _v, "status": "alive"}


_READY_RESPONSE = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ready", "not_ready"]},
        "checks": {"type": "object", "additionalProperties": {"type": "string", "enum": ["ok", "down"]},
                   "example": {"keycloak": "ok", "redis": "ok", "kafka": "ok"}},
    },
}


@app.get("/health/ready", tags=["health"], summary="Readiness probe (Keycloak, Redis, Kafka)",
         responses={200: {"description": "Every dependency answered",
                          "content": {"application/json": {"schema": _READY_RESPONSE}}},
                    503: {"description": "At least one dependency is down; `checks` names which",
                          "content": {"application/json": {"schema": _READY_RESPONSE}}}})
@app.get(f"/api/{_v}/health/ready", tags=["health"], summary="Readiness probe (Keycloak, Redis, Kafka)",
         responses={200: {"description": "Every dependency answered",
                          "content": {"application/json": {"schema": _READY_RESPONSE}}},
                    503: {"description": "At least one dependency is down; `checks` names which",
                          "content": {"application/json": {"schema": _READY_RESPONSE}}}})
async def readiness(request: Request) -> JSONResponse:
    """Readiness: Keycloak (login, tokens), Redis (limits, caches) and the Kafka producer (uploads)
    each answer within a short timeout. Only ok/down per dependency is returned, never why."""
    checks = await check_readiness(request.app, get_settings())
    ready = all(value == "ok" for value in checks.values())
    return JSONResponse(
        {"status": "ready" if ready else "not_ready", "checks": checks},
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
    )


# BF05-17 / VIE01-442: every error the gateway itself produces is one problem document
# (app/core/problem.py) carrying the request's X-Request-ID. What a downstream service or a parser
# said is logged against that ID, never returned.
_error_logger = logging.getLogger("gateway.errors")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    detail, code, extra = from_http_exception_detail(exc.detail)
    return problem_response(request, exc.status_code, detail, code=code, headers=exc.headers, **extra)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Where and what, not the submitted value itself (`input`) or pydantic's internals (`ctx`, `url`).
    errors = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
              for e in exc.errors()]
    return problem_response(request, status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "The request is not valid; see errors", code="validation_error", errors=errors)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    # Keeps the limit text ("3 per 1 hour"). Retry-After is the limit's window: every limiter
    # here is fixed-window, so the counter resets within it (an upper bound, never too short).
    item = getattr(exc.limit, "limit", None)
    window = item.get_expiry() if item is not None else None
    return problem_response(request, status.HTTP_429_TOO_MANY_REQUESTS,
                            f"Too many requests (limit: {exc.detail}); slow down", code="rate_limit_exceeded",
                            headers={"Retry-After": str(window)} if window else None)


@app.exception_handler(httpx.HTTPStatusError)
async def downstream_http_status_handler(request: Request, exc: httpx.HTTPStatusError):
    # The service's body is logged against the request ID, never returned (VIE01-442).
    return upstream_problem(request, exc.response.status_code, exc.response.text,
                            url=exc.request.url, headers=exc.response.headers)


@app.exception_handler(httpx.RequestError)
async def downstream_unreachable_handler(request: Request, exc: httpx.RequestError):
    return upstream_unreachable(request, exc)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    _error_logger.exception("unhandled exception: request_id=%s", request_id(request), exc_info=exc)
    # This handler runs outside RequestLoggingMiddleware, which never sees the reply: set the
    # X-Request-ID header here so it matches the body's request_id.
    rid = request_id(request)
    return problem_response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "An unexpected error occurred",
                            code="internal_error", headers={"X-Request-ID": rid})
