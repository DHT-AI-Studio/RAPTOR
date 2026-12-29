from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import APIRouter, Depends, FastAPI, Response, status
from fastapi.responses import RedirectResponse
from prometheus_fastapi_instrumentator import Instrumentator
from raptor_tracing import init_tracing

from app.core import openapi_security
from app.core.config import get_settings
from app.core.service_auth import ServiceAuthMiddleware
from app.core.service_auth import describe as describe_service_auth
from app.core.user_auth import describe as describe_user_auth
from app.core.user_auth import require_guardrail_admin
from app.db import connection as db_conn
from app.db import redis_conn
from app.db import repo as policy_repo
from app.engine import policy_store
from app.engine.models import PolicyDetail
from app.engine.policy_store import ACTIVE_POLICY_CACHE_KEY, ACTIVE_POLICY_CACHE_TTL
from app.routers import (
    check_guard,
    check_policy,
    check_policy_llm,
    check_v0_2,
    coverage,
    debug_policy_check_llm,
    guardrail,
    guardrail_policies,
    infer_llama_guard_vision,
    infer_shieldgemma2,
    moderation_flags,
    proxy_ollama,
    proxy_openai,
    system,
)
from app.routers.check_guard import close_client as close_guard_client
from app.services import state
from app.services.model_resource_manager import (
    shutdown_manager as shutdown_model_manager,
)
from app.services.proxy_checker import close_checker_client
from app.services.proxy_shared import close_forward_client

_DEFAULT_TIMEZONE = "Asia/Taipei"

# GB-17 / VIE01-245 startup-check messages (exact wording from the ticket).
GUARD_MODEL_UNREACHABLE = "Guard model %s unreachable at %s — guardrail will fail open"
NO_ACTIVE_POLICY = "Guardrail enabled but no active policy configured — run seed_default_policy.py"


def _apply_timezone(name: str) -> str | None:
    """Wire TIMEZONE to os.environ["TZ"] (GB-17), so log timestamps and any
    time.localtime() use it. Returns an error text when `name` is not a valid
    IANA zone; the default zone is applied instead."""
    error = None
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        error = f"invalid TIMEZONE {name!r} ({exc}), using {_DEFAULT_TIMEZONE}"
        name = _DEFAULT_TIMEZONE
    os.environ["TZ"] = name
    time.tzset()
    return error


def _configure_logging(log_level: str) -> None:
    class _TZFmt(logging.Formatter):
        def formatTime(self, record, datefmt=None):
            # Local time of the zone _apply_timezone() set (was a fixed UTC+8).
            dt = datetime.fromtimestamp(record.created).astimezone()
            return dt.strftime(datefmt) if datefmt else dt.isoformat()

    fmt = _TZFmt("%(asctime)s %(levelname)s %(name)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler = logging.StreamHandler()
    handler.setFormatter(fmt)
    logging.root.handlers = [handler]
    logging.root.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    _configure_routine_log_filters(log_level)


_ROUTINE_PATHS = frozenset({"/health", "/metrics"})

# Pure transport / runtime libraries: per-connection and heartbeat chatter, never an application
# event. Pinned to WARNING whatever LOG_LEVEL is, so LOG_LEVEL=DEBUG shows app.* detail only.
_TRANSPORT_LOGGERS = ("httpcore", "hpack", "aiokafka", "kafka", "asyncio", "urllib3",
                      "multipart", "python_multipart", "filelock")


class _HealthAccessFilter(logging.Filter):
    """Drop uvicorn access lines for successful `GET /health` (docker healthcheck, every 15s) and
    `GET /metrics` (Prometheus scrape).

    Other paths and non-200 responses are still logged."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            method, path, status_code = args[1], args[2], args[4]
            if method == "GET" and str(path).split("?", 1)[0] in _ROUTINE_PATHS and status_code == 200:
                return False
        return True


class _OllamaTagsFilter(logging.Filter):
    """Drop httpx's INFO line for a successful `GET .../api/tags` (made by every /health call).

    Failed requests and other URLs are still logged."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not ("GET " in msg and "/api/tags" in msg and '"HTTP/1.1 200 OK"' in msg)


def _configure_routine_log_filters(log_level: str) -> None:
    """Silence what repeats without anything happening, at every level (DEBUG included): the
    healthcheck / scrape access lines, the healthcheck's Ollama tags call, and transport chatter.
    Failures still log. `log_level` is kept for the call signature; the result is the same."""
    pairs = (("uvicorn.access", _HealthAccessFilter), ("httpx", _OllamaTagsFilter))
    for logger_name, filter_cls in pairs:
        target = logging.getLogger(logger_name)
        for existing in [f for f in target.filters if isinstance(f, filter_cls)]:
            target.removeFilter(existing)
        target.addFilter(filter_cls())
    for logger_name in _TRANSPORT_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


async def _check_model(ollama_url: str, model: str) -> None:
    log = logging.getLogger(__name__)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            resp.raise_for_status()
            available = [m["name"] for m in resp.json().get("models", [])]
        if model not in available:
            log.warning("model '%s' not found on Ollama. Available: %s", model, available)
        else:
            log.info("model '%s' verified.", model)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        log.warning("Cannot verify model '%s' at startup: %s", model, exc)


async def _check_guard_models(settings, log: logging.Logger) -> bool:
    """GB-17 startup check: log ERROR for each configured guard model that is
    not usable on Ollama — Ollama unreachable, or the model not pulled there.
    Never raises (startup logs and continues). Returns whether all are reachable."""
    url = settings.ollama_url
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{url}/api/tags")
            resp.raise_for_status()
            available = {m["name"] for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        for m in settings.active_models:
            log.error(GUARD_MODEL_UNREACHABLE + " (%s)", m, url, str(exc) or type(exc).__name__)
        return False
    ok = True
    for m in settings.active_models:
        if m in available:
            log.info("guard model '%s' verified.", m)
        else:
            log.error(GUARD_MODEL_UNREACHABLE + " (model not on Ollama)", m, url)
            ok = False
    return ok


async def _ensure_active_policy(log: logging.Logger) -> PolicyDetail | None:
    """Runs at startup when the active-policy cache-warm attempt below found
    no active policy — falls back to the built-in default Standard Policy
    (app/engine/policy_store.py::ensure_default_policy_active(), which
    creates it if it's never existed, or just reactivates it if it already
    does). This is the exact same fallback a runtime
    `PUT /guardrail/policies/{id}/deactivate` triggers when it leaves nothing
    active, so "there's always an active policy" holds as one general
    invariant rather than a startup-only special case.

    This happens here, at boot with a live Postgres connection, not at
    `docker build` time (no database is reachable during an image build), so
    a fresh deployment always ends up with an active policy with zero manual
    steps. If the fallback itself fails, startup carries on without an active
    policy — and, when the guardrail is enabled, says so loudly, since every
    safety decision then rests on the guard models' built-in judgment alone.
    """
    try:
        policy = await policy_store.ensure_default_policy_active()
    except Exception as exc:
        log.exception("could not activate the default Standard Policy: %s", exc)
        if get_settings().gr_default_enabled:
            log.warning(NO_ACTIVE_POLICY)
        return None
    log.info("no active policy — activated default Standard Policy: %s v%s", policy.name, policy.version)
    return policy


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    tz_error = _apply_timezone(settings.timezone)
    _configure_logging(settings.log_level)
    log = logging.getLogger(__name__)
    if tz_error:
        log.warning(tz_error)
    # Logged here, not only in ServiceAuthMiddleware.__init__: that runs before any handler exists.
    log.info(describe_service_auth(settings))
    log.info(describe_user_auth(settings))
    log.info(
        "23-guardrail-service starting — proxy_model=%s guard_models=%s ollama=%s",
        settings.proxy_model,
        settings.active_models,
        settings.ollama_url,
    )

    # Policy storage: Postgres pool + schema
    await db_conn.init_db(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        database=settings.postgres_db,
    )

    # Active-policy cache: Redis
    await redis_conn.init_redis(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_password,
        db=settings.redis_db,
    )

    # Global enable/disable switch: seed from GR_DEFAULT_ENABLED on a cold Redis
    await state.init_default_state()

    # Warm the Redis cache from Postgres so the first /policy/check/* call
    # after a restart doesn't have to fall back to a DB query.
    pool = await db_conn.get_pool()
    active_row = await policy_repo.get_active_policy(pool)
    policy: PolicyDetail | None = None
    if active_row is not None:
        policy = PolicyDetail(
            id=active_row["id"], name=active_row["name"], version=active_row["version"],
            raw_content=active_row["raw_content"],
            content_llama_guard=active_row["content_llama_guard"],
            content_granite_guardian=active_row["content_granite_guardian"],
            content_gpt_oss_safeguard=active_row["content_gpt_oss_safeguard"],
            is_active=active_row["is_active"], created_at=active_row["created_at"],
        )
    else:
        policy = await _ensure_active_policy(log)

    if policy is not None:
        redis = await redis_conn.get_redis()
        await redis.set(ACTIVE_POLICY_CACHE_KEY, policy.model_dump_json(), ex=ACTIVE_POLICY_CACHE_TTL)
        log.info("warmed active-policy cache: %s v%s", policy.name, policy.version)

    # GB-17 startup checks: log and continue, never block startup. The
    # confidence-based classifier model and the guard model(s) (Llama-Guard3 /
    # Granite / GPT-OSS) are checked in parallel.
    await asyncio.gather(
        _check_model(settings.ollama_url, settings.proxy_model),
        _check_guard_models(settings, log),
    )

    log.info("23-guardrail-service ready")
    yield

    await asyncio.to_thread(shutdown_model_manager)
    await close_checker_client()
    await close_forward_client()
    await close_guard_client()
    await db_conn.close_db()
    await redis_conn.close_redis()
    log.info("23-guardrail-service shutdown complete")


app = FastAPI(
    title="Raptor Guardrail Service",
    description=(
        "Content moderation for the Raptor platform — confidence-based proxy, "
        "multi-model guard classification, and a deterministic policy engine.\n\n"
        "## Endpoints\n\n"
        "| Group | Prefix | Description |\n"
        "|---|---|---|\n"
        "| Proxy | `/api/generate` | Confidence-based guard |\n"
        "| OpenAI proxy | `/v1/chat/completions`, `/v1/models` | Guarded OpenAI-compatible proxy to PROXY_UPSTREAM_URL (module 07): input/output checked, upstream response returned unchanged |\n"
        "| Guard (deprecated) | `/guard/check/*` | Llama-Guard3 / Granite / GPT-OSS (S1-S14), no policy — "
        "use `POST /guardrail/policy/decide` (conversation: `/api/v0.2/check/conversation`; removed in v1.0) |\n"
        "| Policy | `/policy/check/*` | Deterministic: signal extraction + Python rule matching |\n"
        "| Policy (LLM-judged) | `/policy/check/llm/*` | Same multi-model guard dispatch as `/guard/check/*`, "
        "with the active policy as the system prompt |\n"
        "| Policy Admin | `/guardrail/policies*` | Upload/list/activate/delete versioned policies (PostgreSQL + Redis) |\n"
        "| Guard check (policy-aware) | `/api/v0.2/check/*`, `/api/v0.2/debug/check/*` | Same check as the decision API, `CheckResponse` shape: "
        "regex pre-pass, then policy-aware (active policy) or fixed-guard-prompt multi-model check, "
        "final verdict via the GB-4 rule engine |\n"
        "| Policy decision | `/guardrail/policy/decide` | Canonical allow/redact/warn/block decision callers integrate with (GRD-X1), "
        "same check as `/api/v0.2/check/*` |\n"
        "| Coverage | `/guardrail/coverage` | Which endpoints screen content and which apply the policy |\n"
        "| Image Guard | `/infer/Llama-Guard-3-11B-Vision`, `/infer/google-shieldgemma-2` | "
        "Direct GPU inference via `transformers` — image safety classification (multipart image upload) |\n"
    ),
    version="0.5.1",
    lifespan=lifespan,
    # Keep what was entered under "Authorize" across reloads (browser-local, see openapi_security).
    swagger_ui_parameters={"persistAuthorization": True},
)
app.description += openapi_security.DOCS_AUTH_HELP

Instrumentator().instrument(app).expose(app)
init_tracing(app, "guardrail-service")

# CF-3 / GRD-X2: service-to-service auth. A no-op unless SERVICE_AUTH_ENABLED=true;
# misconfiguration with the flag on fails startup (fail closed).
app.add_middleware(ServiceAuthMiddleware, settings=get_settings())

app.include_router(proxy_ollama.router)
# No prefix: the router already declares /v1/chat/completions and /v1/models
# (a prefix="/v1" here would make them /v1/v1/...).
app.include_router(proxy_openai.router)
proxy_openai.MOUNTED = True
app.include_router(infer_llama_guard_vision.router)
app.include_router(infer_shieldgemma2.router)
app.include_router(check_guard.router, prefix="/guard")
app.include_router(check_policy.router, prefix="/policy")
app.include_router(check_policy_llm.router, prefix="/policy")
# CF-3 / GRD-X2 dual identity: admin routers need the service token (middleware above) AND the
# calling user's token with the guardrail-admin role (X-User-Authorization, app/core/user_auth.py).
# Always mount admin routers through _include_admin: it also records them in ADMIN_ROUTERS, which
# the Swagger "Authorize" schema (openapi_security) uses to mark which operations need both tokens.
ADMIN_ROUTERS: list[tuple[str, APIRouter]] = []


def _include_admin(router: APIRouter, prefix: str) -> None:
    app.include_router(router, prefix=prefix, dependencies=[Depends(require_guardrail_admin)])
    ADMIN_ROUTERS.append((prefix, router))


_include_admin(guardrail_policies.router, "/guardrail")
app.include_router(guardrail.router, prefix="/guardrail")   # GB-4 /guardrail/check/*, GRD-X1 /guardrail/policy/decide
app.include_router(coverage.router, prefix="/guardrail")         # legacy /guardrail/coverage
app.include_router(coverage.router, prefix="/api/0.5/guardrail")
_include_admin(system.router, "/guardrail")  # global enable/disable /guardrail/system/*
app.include_router(debug_policy_check_llm.router, prefix="/debug")  # debug /debug/policy/check/llm/*
app.include_router(check_v0_2.router, prefix="/api/v0.2")  # policy-aware /api/v0.2/{check,debug/check}/* (same check as /guardrail/policy/decide)
app.include_router(moderation_flags.router, prefix="/moderation")  # CM-5 /moderation/flags/*


# Swagger "Authorize": declare the service token / admin user token so /docs can send them.
openapi_security.install(app, ADMIN_ROUTERS)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


async def _missing_guard_models(settings) -> tuple[list[str] | None, str | None]:
    """Which configured guard models Ollama does not have.

    Returns (missing, error). `error` is set when Ollama could not be asked at
    all, which is a different failure from "asked, and the model is not there".
    """
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_url}/api/tags")
            resp.raise_for_status()
            available = {m["name"] for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        return None, str(exc)
    return [m for m in settings.active_models if m not in available], None


async def _active_policy_configured() -> bool:
    """Whether PostgreSQL has an active policy right now (GB-17 /health field).
    False when the database can't be asked."""
    try:
        pool = await db_conn.get_pool()
        return await policy_repo.get_active_policy(pool) is not None
    except Exception as exc:  # noqa: BLE001 -- asyncpg/pool errors aren't narrowly documented; reported as False, logged
        logging.getLogger(__name__).warning("active-policy check failed: %s", exc)
        return False


@app.get("/health", tags=["Health"], summary="Service health check")
async def health(response: Response):
    """Reports unhealthy when a configured guard model is not on Ollama.

    A missing guard model does not fail requests: the check endpoint returns 502,
    Module 07's hook is fail-open by design, and inference carries on unguarded.
    That is the dangerous case — nothing is blocked and nothing looks wrong. So
    the condition is surfaced where it cannot be missed instead: 503 here makes
    the container healthcheck fail, so a deploy with an unpulled guard model
    never comes up green.

    Checked live rather than cached from startup, so pulling the model afterwards
    clears the condition without a restart, and deleting it is noticed.
    """
    settings = get_settings()
    log = logging.getLogger(__name__)
    try:
        guardrail_enabled = await state.is_enabled()
        enabled_error = None
    except Exception as e:  # noqa: BLE001 -- redis-py's exception surface isn't narrowly documented; now logged and drives the degraded/503 status below
        log.warning(f"guardrail enabled-state check failed: {e}")
        guardrail_enabled = None
        enabled_error = str(e)
    body = {
        "status":            "ok",
        "guardrail_enabled": guardrail_enabled,
        "service":           "23-guardrail-service",
        "proxy_model":        settings.proxy_model,
        "proxy_mode":         settings.proxy_mode,
        "guard_models":       settings.active_models,
        "guard_mode":         f"{len(settings.active_models)}-model" if len(settings.active_models) > 1 else "single",
        "ollama_url":         settings.ollama_url,
    }

    missing, error = await _missing_guard_models(settings)
    # GB-17: both checked live, like the guard models above, so they clear
    # without a restart.
    body["guard_model_reachable"] = error is None and not missing
    body["active_policy_configured"] = await _active_policy_configured()
    if enabled_error is not None:
        body["status"] = "degraded"
        body["reason"] = (f"cannot determine guardrail enabled state (Redis unreachable?): {enabled_error} — "
                          f"checker.check() calls is_enabled() unguarded, so every request is failing open right now.")
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif error is not None:
        body["status"] = "degraded"
        body["reason"] = f"cannot reach Ollama to verify guard models: {error}"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif missing:
        body["status"] = "degraded"
        body["reason"] = (f"guard model(s) not on Ollama: {', '.join(missing)} — "
                          f"guardrail checks will fail and inference will run unguarded. "
                          f"Pull them (e.g. `ollama pull {missing[0]}`) or set GUARD_MODEL.")
        body["missing_guard_models"] = missing
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return body
