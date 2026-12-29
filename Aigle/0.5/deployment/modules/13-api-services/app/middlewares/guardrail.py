"""Guardrail input/output screening (V04-10 / GB-19 / VIE01-379, Module 13).

Every route listed in `settings.guardrail_routes` (`{path: body_field}`,
GATEWAY_GUARDRAIL_ROUTES) gets its input screened against the Guardrail Service
(module 23) before it runs:

    POST {GUARDRAIL_URL}/guardrail/policy/decide  direction=input

Three of those routes -- `POST /api/{v}/chat/completions`, `POST /api/{v}/a2a/query`,
and `POST /api/{v}/chat/chat` (the RAG chat pipeline, module 15) -- also get their
*output* screened the same way (direction=output), by `GuardrailMiddleware` below.
The other routes (search/docagent) are input-only: they return retrieved content,
not LLM-generated content, so there is nothing equivalent to screen on the way out.

decide is module 23's canonical policy-aware decision API (GRD-X1): it applies the
active policy (or, with none, each guard model's fixed guard prompt) and writes every
non-allow decision to module 23's audit trail -- so each call carries `module="13"`
and the request's `X-Request-ID` (one is generated when the caller sent none).

decide answers allow | warn | redact | block:

* `block` -- input checks: 422 `{"error": "content_policy_violation", "policy_id": <first category>}`
  in strict mode; in audit mode, logged as WARNING and never returned to the caller.
  The output checks (three chat routes) are not mode-aware: a block is a 422 in either mode.
* `warn` -- passes, with a warning logged.
* `redact` -- the checked field is replaced with decide's `redacted_content` (input
  checks only; GuardrailMiddleware's output check also supports this).

Design:

* `GR_ENABLED=true` (default) -- master switch for every check below, input and
  output alike. `false` short-circuits everything to a zero-latency passthrough.
* `GATEWAY_GUARDRAIL_MODE` (default `strict`) is one shared setting for the INPUT
  checks of every route in `guardrail_routes`, chat/completions/a2a/query/chat/chat
  included: `audit` runs the check in a background `asyncio.create_task()` that is
  never awaited and logs an unsafe result as WARNING; `strict` awaits it and
  blocks/redacts. The output checks (three chat routes) are not mode-aware -- they
  enforce in either mode, as GB-19 designed ("the mode never weakens existing
  protection"). Changing this away from `strict` weakens the three original routes'
  input checks too, not just search/docagent -- that is a deliberate consequence of
  unifying the setting, not an oversight.
* `GATEWAY_GUARDRAIL_ROUTES` (`{path: body_field}`, relative to `/api/{v}`) is the
  single enable registry: a path listed here that a `@guardrail_route(...)`-decorated
  endpoint also declares gets checked; removing it disables that route's check with
  no code change. It cannot add a check to a route that was never decorated --
  FastAPI has no way to attach a dependency to a route from outside its own
  registration, so a genuinely new endpoint still needs one `@guardrail_route(...)`
  line, in code, once. `warn_on_unknown_configured_routes()` (called from
  `app/main.py` after every router is included) logs a WARNING for any configured
  path that no decorator anywhere actually claimed, so a typo or a stale entry is
  visible at startup instead of silently doing nothing.
* Every input check runs as a FastAPI dependency chained after `get_current_user`
  (either directly, for chat/completions|a2a/query|chat/chat, which need the
  dependency's return value -- see `_run_input_guardrail`; or via
  `make_route_guardrail_dependency()`, attached through `@guardrail_route(...)`'s
  `dependencies=[...]`, for every other route, which only need the check's side
  effect). Either way, this guarantees an unauthenticated or UMA-denied caller's
  content never reaches the Guardrail Service -- a `BaseHTTPMiddleware` cannot
  guarantee that on its own, since it runs before FastAPI's own dependency
  injection (live-confirmed, before this design: a request with no Authorization
  header at all still got a real 422 `policy_id` back from the old
  middleware-only implementation, instead of the 401 the route's own auth
  dependency would give it moments later).
* Outage policy (BF05-14 / VIE01-439) -- explicit, never implicit. A Guardrail
  Service failure is anything that is not a usable decision: network error,
  timeout, non-2xx (decide's own 503 `guardrail_unavailable` included), or a
  malformed decision (not JSON / not an object / an unknown `decision` / `redact`
  without `redacted_content` / non-list `categories`). It is never read as
  `allow`. It governs every input check running in strict mode, and the output
  checks -- which are not mode-aware and follow this policy in audit mode too:
    - `GATEWAY_GUARDRAIL_ON_FAILURE=closed` (default): the request is refused with
      503 `{"error": "guardrail_unavailable", "reason": ...}` -- input checks before
      the route runs, output checks instead of returning the unscreened answer.
    - routes in `GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES` (or every route with
      `GATEWAY_GUARDRAIL_ON_FAILURE=open`) run in degraded mode: the request passes
      unscreened, with a WARNING ("screening SKIPPED") and a counted skip.
  Audit-mode input checks never block; a failed background check is counted as
  `skipped_audit`.
* Every check is counted in `gateway_guardrail_checks_total{route, direction,
  outcome, reason}` (default Prometheus registry): outcome is the decision
  (allow/warn/redact/block) or `failed_closed` / `skipped_degraded` /
  `skipped_audit`, reason the failure kind (`none` for a real decision). This, not
  module 23's coverage matrix (which only records that a module registered at
  startup), is the evidence that screening actually ran.
* A request with `X-Internal: true` skips every input check (`_check_input`) and
  `GuardrailMiddleware`'s output check. `IngressHeaderStripMiddleware` (CF-3,
  outermost) removes that header from every request entering the gateway, so a
  client can't send it to skip the check -- only a genuinely internal caller
  ever has it. This does not bypass `get_current_user` itself: an internal
  caller still authenticates normally, it just isn't content-screened.
* `GuardrailMiddleware` must run *inside* `LegacyApiAliasMiddleware`, so
  `app/main.py` adds it to the FastAPI app *before* that one (the first
  middleware added ends up innermost). The alias middleware rewrites the legacy
  `/api/0.3/{chat,a2a}/...` and `/api/0.4/{chat,a2a}/...` paths to the canonical
  `/api/{v}/...` before anything inside it runs, so this middleware only ever
  needs to match the canonical path once and legacy callers are covered for free.
* `/chat/chat` forwards to module 15's RAG pipeline, which internally calls
  module 07's `/v1/chat/completions` itself, possibly more than once across a
  multi-turn LangGraph tool-calling loop -- the output check only ever sees the
  single final answer at this route's own boundary, not each internal hop.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.core.problem import from_http_exception_detail, problem_response
from app.core.problem import request_id as _caller_request_id
from app.services import service_identity

logger = logging.getLogger(__name__)

# BF05-14: what every check actually did -- see the module docstring. Low-cardinality labels
# only: route is a guardrail_routes key, reason one of _REASONS or "none".
GUARDRAIL_CHECKS = Counter(
    "gateway_guardrail_checks_total",
    "Guardrail checks by route, direction and outcome (decision, failed_closed, skipped_degraded, "
    "skipped_audit) and failure reason.",
    ["route", "direction", "outcome", "reason"],
)
_DECISIONS = frozenset({"allow", "warn", "redact", "block"})


class GuardrailUnavailable(Exception):
    """The Guardrail Service gave no usable decision. `reason` is one of timeout, unreachable,
    http_status, malformed -- a metric label, so never anything request-specific."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _count(route: str, direction: str, outcome: str, reason: str = "none") -> None:
    GUARDRAIL_CHECKS.labels(route=route, direction=direction, outcome=outcome, reason=reason).inc()


def _count_decision(route: str, direction: str, decision: dict[str, Any] | None) -> None:
    if decision is not None:
        _count(route, direction, decision["decision"])


def _fails_closed(settings, route: str) -> bool:
    return settings.guardrail_on_failure == "closed" and route not in settings.guardrail_fail_open_routes


def _on_unavailable(settings, route: str, direction: str, exc: GuardrailUnavailable, request_id: str) -> bool:
    """Apply the strict-mode outage policy: count and log the failure, and return True when the
    request must be refused (fail closed) or False when it passes unscreened (degraded)."""
    if _fails_closed(settings, route):
        _count(route, direction, "failed_closed", exc.reason)
        logger.warning("[guardrail] %s screening unavailable (%s), failing CLOSED: request_id=%s route=%s",
                       direction, exc, request_id, route)
        return True
    _count(route, direction, "skipped_degraded", exc.reason)
    logger.warning("[guardrail] %s screening SKIPPED (degraded fail-open, %s): request_id=%s route=%s",
                   direction, exc, request_id, route)
    return False


def _unavailable_body(exc: GuardrailUnavailable) -> dict[str, str]:
    """The 503 reply's members; main.py's HTTPException handler (input side) and
    problem_response (output side) both turn it into a problem document."""
    return {"error": "guardrail_unavailable", "message": "Content screening is unavailable", "reason": exc.reason}


FieldExtractor = Callable[[dict[str, Any]], str]
# Writes redacted text back where the paired FieldExtractor read it; returns
# whether the body had that field to write.
FieldWriter = Callable[[dict[str, Any], str], bool]


def _text_of(content: Any) -> str:
    """Flatten OpenAI-style message content — a plain string, or a list of
    `{"type": "text", "text": ...}` parts (the multimodal/vision-client format).
    Mirrors module 07's `src/api/openai_api.py::_plain_message()`; without this,
    any client that sends content as parts (common — several front ends always
    use the array form, even for plain text) silently skips the input check,
    since `body.get("content")` would be a list, not a str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def _last_user(body: dict[str, Any]) -> dict[str, Any] | None:
    for m in reversed(body.get("messages") or []):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        # Case-insensitive: a real client sent role: "User" (capital U) — Ollama's
        # chat template doesn't care about role casing so the request still worked
        # end-to-end, but an exact "user" match here silently found no message,
        # emptied the input-check content, and skipped the check entirely with no
        # error or log (`_decide()` treats empty content as nothing-to-check). That's
        # exactly the production symptom: only /guardrail/check/output ever showed
        # up in the logs, never /guardrail/check/input.
        if isinstance(role, str) and role.strip().lower() == "user":
            return m
    return None


def _last_user_message(body: dict[str, Any]) -> str:
    m = _last_user(body)
    return _text_of(m.get("content")) if m is not None else ""


def _set_last_user_message(body: dict[str, Any], text: str) -> bool:
    """Replace the last user message's text. A parts array keeps its non-text
    parts (e.g. images), with all its text parts replaced by one — `_text_of`
    joined them into the single string that was checked and redacted."""
    m = _last_user(body)
    if m is None:
        return False
    content = m.get("content")
    if isinstance(content, list):
        others = [p for p in content if not (isinstance(p, dict) and p.get("type") == "text")]
        m["content"] = [{"type": "text", "text": text}, *others]
    else:
        m["content"] = text
    return True


def _first_choice_message(body: dict[str, Any]) -> str:
    try:
        content = body["choices"][0]["message"]["content"]
        return content if isinstance(content, str) else ""
    except (KeyError, IndexError, TypeError):
        return ""


def _set_first_choice_message(body: dict[str, Any], text: str) -> bool:
    try:
        body["choices"][0]["message"]["content"] = text
        return True
    except (KeyError, IndexError, TypeError):
        return False


def _field(name: str) -> FieldExtractor:
    def _get(body: dict[str, Any]) -> str:
        value = body.get(name)
        return value if isinstance(value, str) else ""
    return _get


def _set_field(name: str) -> FieldWriter:
    def _set(body: dict[str, Any], text: str) -> bool:
        if not isinstance(body.get(name), str):
            return False
        body[name] = text
        return True
    return _set


def _redacted(decision: dict[str, Any] | None) -> str | None:
    if not decision or decision.get("decision") != "redact":
        return None
    text = decision.get("redacted_content")
    return text if isinstance(text, str) else None


def _blocked(request: Request, decision: dict[str, Any] | None) -> JSONResponse | None:
    if not decision or decision.get("decision") != "block":
        return None
    # `categories` (guard-model codes, e.g. "S1") can legitimately be empty on a
    # block — a rule-engine policy decided it, or granite-guardian's native format
    # has no per-category id (see module 23's README). First one, if any, is the
    # closest thing decide has to a `policy_id`.
    categories = decision.get("categories") or []
    return problem_response(request, 422, "This request was blocked by content policy",
                            code="content_policy_violation", policy_id=categories[0] if categories else None)


async def _parse_json_body(request: Request) -> dict[str, Any]:
    raw_body = await request.body()
    try:
        body = json.loads(raw_body) if raw_body else {}
        return body if isinstance(body, dict) else {}
    except json.JSONDecodeError:
        return {}


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


async def _read_fields(request: Request) -> dict[str, Any]:
    """The request's JSON object body, or its form fields (strings only). The body
    is cached by request.body(), so the route still receives it."""
    content_type = request.headers.get("content-type", "").lower()
    raw = await request.body()
    if content_type.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        form = await request.form()  # parses the cached body above
        try:
            return {k: v for k, v in form.multi_items() if isinstance(v, str)}
        finally:
            await form.close()
    try:
        payload = json.loads(raw) if raw else {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _lookup(data: dict[str, Any], body_field: str) -> Any:
    """`a.b` walks nested objects; a JSON string on the way (a form field) is decoded."""
    value: Any = data
    for part in body_field.split("."):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return None
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _validated_decision(result: Any) -> dict[str, Any]:
    """decide's answer, or ValueError when it isn't one this gateway can act on -- an unknown
    decision used to be read as allow, and a redact with no text passed the original unredacted."""
    if not isinstance(result, dict):
        raise ValueError(f"expected a decision object, got {type(result).__name__}")
    decision = result.get("decision")
    if decision not in _DECISIONS:
        raise ValueError(f"unknown decision {decision!r}")
    if decision == "redact" and not isinstance(result.get("redacted_content"), str):
        raise ValueError("redact decision without redacted_content")
    if not isinstance(result.get("categories") or [], list):
        raise ValueError("categories is not a list")
    return result


_CONNECT_TIMEOUT = 2.0


def _route_client(settings) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(settings.guardrail_timeout, connect=_CONNECT_TIMEOUT))


def _category(decision: dict[str, Any]) -> str | None:
    categories = decision.get("categories") or []
    return categories[0] if categories else None


def _log_unsafe(decision: dict[str, Any] | None, request_id: str, path: str) -> None:
    if not decision or decision.get("decision", "allow") == "allow":
        return
    logger.warning(
        "[guardrail] unsafe content: request_id=%s path=%s category=%s decision=%s",
        request_id, path, _category(decision), decision.get("decision"),
    )


# Strong references to running audit-mode checks; asyncio only keeps weak ones.
_BACKGROUND: set[asyncio.Task] = set()


async def _check_input(request: Request, path: str, content: str) -> str | None:
    """Single place every input check funnels through, called either directly by
    `_run_input_guardrail` (chat/completions, a2a/query, chat/chat -- these need
    the redacted text back) or by `make_route_guardrail_dependency()`'s dependency
    (every other route -- these only need the block/log side effect). *path* is
    this route's own key in `settings.guardrail_routes` (e.g. "/chat/completions"),
    used both to decide whether this route is enabled at all and for logging.

    Returns the redacted text to use in place of *content* (strict mode, decide
    said redact), or None (nothing to change). Raises HTTPException(422) in strict
    mode on a block. In audit mode, the check runs in the background and this
    always returns None immediately -- audit mode never redacts, since redaction
    requires waiting for the decision before the route can use it.
    """
    settings = get_settings()
    if not settings.gr_enabled or path not in settings.guardrail_routes:
        return None
    if request.headers.get("x-internal", "").strip().lower() == "true":
        return None
    if not content or not content.strip():
        return None
    # The same id as the X-Request-ID header and the problem document's request_id.
    request_id = getattr(request.state, "guardrail_request_id", None) or _caller_request_id(request)
    request.state.guardrail_request_id = request_id

    if settings.guardrail_mode != "strict":
        task = asyncio.create_task(GuardrailMiddleware._audit(settings, content, request_id, path))
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)
        return None

    try:
        async with _route_client(settings) as client:
            decision = await GuardrailMiddleware._decide(client, settings, content, "input", request_id,
                                                         log_warn=False)
    except GuardrailUnavailable as exc:
        if _on_unavailable(settings, path, "input", exc, request_id):
            raise HTTPException(status_code=503, detail=_unavailable_body(exc)) from None
        return None
    _count_decision(path, "input", decision)
    _log_unsafe(decision, request_id, path)
    if decision and decision.get("decision") == "block":
        categories = decision.get("categories") or []
        raise HTTPException(
            status_code=422,
            detail={"error": "content_policy_violation", "message": "This request was blocked by content policy",
                    "policy_id": categories[0] if categories else None},
        )
    return _redacted(decision)


async def _run_input_guardrail(
    request: Request, body: dict[str, Any], path: str, extract: FieldExtractor, write: FieldWriter,
) -> dict[str, Any]:
    """Shared body for every *_guardrail_dependency below: block/redact *body*'s screenable
    field via `_check_input`, then return *body* (or the typed model it was validated into)
    for the route to consume as its own body parameter via Depends(...) -- the caller must
    not declare a separate Body(...)/typed parameter of its own: FastAPI resolves a route's
    own body parameter independently of what a dependency does to request._body, so a
    redaction made there would never reach the route (confirmed empirically before this was
    written)."""
    redacted = await _check_input(request, path, extract(body))
    if redacted is not None:
        write(body, redacted)
    return body


# Every config_key any @guardrail_route(...) call has ever declared, regardless of whether
# settings.guardrail_routes actually enables it right now -- used by
# warn_on_unknown_configured_routes() to flag a configured path nothing claims. Declared here
# (used below, before the @guardrail_route-based registrations further down) so the three
# routes that don't go through that decorator -- they need their dependency's return value,
# which only a route's own parameter (not dependencies=[...]) can give them -- still register
# themselves the same way.
_KNOWN_PATHS: set[str] = set()
_KNOWN_PATHS.add("/chat/completions")


async def guardrail_input_dependency(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """chat/completions' input guardrail -- see _run_input_guardrail. The route's own `body`
    parameter must come from this dependency, not a separate Body(...) declaration."""
    body = await _parse_json_body(request)
    return await _run_input_guardrail(request, body, "/chat/completions", _last_user_message, _set_last_user_message)


def make_route_guardrail_dependency(config_key: str, field_path: str, *, only_when: tuple[str, str] | None = None):
    """Factory for a void FastAPI dependency that screens *field_path* of the request body
    (dotted for a nested field; see `_lookup`) -- used by every route that doesn't need the
    check's return value (no redaction), attached via `@guardrail_route` below rather than
    declared directly. Chained after get_current_user so an unauthenticated caller's content
    never reaches the Guardrail Service, same guarantee as `_run_input_guardrail` above.
    *config_key* is this route's own key in `settings.guardrail_routes` -- the route's full
    logical path (e.g. "/search/hybrid"), not necessarily what `router.api_route()` was given
    (a router's own prefix, set later by `app.include_router(..., prefix=...)`, isn't known
    at decoration time). `only_when` skips the check unless
    `data[only_when[0]] == only_when[1]` (DocAgent: only task=qa).

    A route using this on a multipart/form body must read its own fields from `request.form()`
    inside the handler, never its own `Form(...)`/`Body(...)` parameters -- FastAPI resolves a
    route's own body/form parameters and its `dependencies=[...]` concurrently, not strictly
    this dependency first, so a route's own `Form(...)` param and this dependency's `_read_fields`
    call race to consume `request.stream()` independently; whichever loses sees Starlette raise
    `RuntimeError("Stream consumed")`. This is specific to multipart/form bodies (confirmed by a
    real failure in this file's own tests) -- a JSON body is unaffected (`request.body()` is safe
    to call from both sides, confirmed live against a real `search.py` route)."""
    async def _dependency(
        request: Request,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> None:
        data = await _read_fields(request)
        if only_when is not None and data.get(only_when[0]) != only_when[1]:
            return
        content = _lookup(data, field_path)
        if not isinstance(content, str):
            return
        await _check_input(request, config_key, content)
    return _dependency


def guardrail_route(router: APIRouter, route_path: str, config_key: str, field_path: str, *,
                     only_when: tuple[str, str] | None = None, methods: tuple[str, ...] = ("POST",), **kwargs):
    """Registers *route_path* on *router* exactly like `router.post(route_path, **kwargs)`
    (every other decorator kwarg -- tags, summary, description, response_model, status_code
    -- passes through unchanged), with the guardrail input-check dependency attached iff
    *config_key* (this route's full logical path, e.g. "/search/hybrid" -- see
    `make_route_guardrail_dependency`) is listed in `settings.guardrail_routes` at import
    time. Removing *config_key* from that setting and restarting disables the check with no
    code change; it cannot add a check to a route that was never decorated with this in the
    first place -- FastAPI has no way to attach a dependency to a route from outside its own
    registration. A genuinely new endpoint still needs this decorator once, in code;
    `GATEWAY_GUARDRAIL_ROUTES` only toggles enable/field among routes that already carry it."""
    _KNOWN_PATHS.add(config_key)

    def _decorator(func):
        dependencies = list(kwargs.pop("dependencies", []))
        if config_key in get_settings().guardrail_routes:
            dependencies.append(
                Depends(make_route_guardrail_dependency(config_key, field_path, only_when=only_when)))
        return router.api_route(route_path, methods=list(methods), dependencies=dependencies, **kwargs)(func)
    return _decorator


def warn_on_unknown_configured_routes() -> None:
    """Call once from app/main.py, after every router is included, so every
    @guardrail_route(...) call has already run and registered itself in
    _KNOWN_PATHS. Logs a WARNING for each settings.guardrail_routes path that no
    decorator anywhere actually claimed -- a typo'd or stale .env entry is
    otherwise silently inert, never checked, no error."""
    settings = get_settings()
    unknown = set(settings.guardrail_routes) - _KNOWN_PATHS
    for path in sorted(unknown):
        logger.warning(
            "[guardrail] GATEWAY_GUARDRAIL_ROUTES lists %s, but no route registers a "
            "guardrail check for it -- typo, or a route that no longer exists?", path,
        )
    for path in sorted(set(settings.guardrail_fail_open_routes) - set(settings.guardrail_routes)):
        logger.warning(
            "[guardrail] GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES lists %s, which is not a guarded route "
            "(GATEWAY_GUARDRAIL_ROUTES) -- typo?", path,
        )
    logger.info("[guardrail] mode=%s on_failure=%s fail_open_routes=%s", settings.guardrail_mode,
                settings.guardrail_on_failure, sorted(settings.guardrail_fail_open_routes))


class GuardrailMiddleware(BaseHTTPMiddleware):
    """Output-only Guardrail Service check for chat/completions, a2a/query, and chat/chat.
    Input screening for these (and every other guarded route) happens in a FastAPI
    dependency instead -- see the module docstring."""

    async def dispatch(self, request: Request, call_next) -> Response:
        settings = get_settings()
        if not settings.gr_enabled:
            return await call_next(request)
        if request.headers.get("x-internal", "").strip().lower() == "true":
            return await call_next(request)

        v = settings.api_version
        output_routes: dict[tuple, tuple] = {
            (f"/api/{v}/chat/completions", "POST"): ("/chat/completions", _first_choice_message,
                                                      _set_first_choice_message),
            (f"/api/{v}/a2a/query", "POST"): ("/a2a/query", _field("answer"), _set_field("answer")),
            (f"/api/{v}/chat/chat", "POST"): ("/chat/chat", _field("response"), _set_field("response")),
        }
        fields = output_routes.get((request.url.path, request.method))
        if fields is None:
            return await call_next(request)

        route, output_field, set_output_field = fields
        request_id = _caller_request_id(request)   # = X-Request-ID header and problem request_id
        # The input dependency reads this so its own decide call and this middleware's
        # output decide call share one request_id in module 23's audit trail.
        request.state.guardrail_request_id = request_id

        response = await call_next(request)
        if response.status_code >= 400:
            return response
        return await self._screen_output(request, response, settings, request_id, output_field, set_output_field,
                                         route)

    @staticmethod
    async def _screen_output(
        request: Request, response: Response, settings, request_id: str, output_field: FieldExtractor,
        set_output_field: FieldWriter, route: str,
    ) -> Response:
        """Read *response*'s body, check it against Module 23, block/redact, and return the
        (possibly rebuilt) Response."""
        body = b"".join([chunk async for chunk in response.body_iterator])

        try:
            resp_payload = json.loads(body) if body else {}
            if not isinstance(resp_payload, dict):
                resp_payload = {}
        except json.JSONDecodeError:
            resp_payload = {}

        try:
            async with _route_client(settings) as client:
                decision = await GuardrailMiddleware._decide(client, settings, output_field(resp_payload), "output",
                                                             request_id)
        except GuardrailUnavailable as exc:
            if _on_unavailable(settings, route, "output", exc, request_id):
                detail, code, extra = from_http_exception_detail(_unavailable_body(exc))
                return problem_response(request, 503, detail, code=code, **extra)
            decision = None  # degraded: the original, unscreened body goes back
        else:
            _count_decision(route, "output", decision)
        blocked = _blocked(request, decision)
        if blocked is not None:
            return blocked

        headers = dict(response.headers)
        redacted = _redacted(decision)
        if redacted is not None and set_output_field(resp_payload, redacted):
            body = _json_bytes(resp_payload)
            headers.pop("content-length", None)            # recomputed by Response for the new body

        return Response(
            content=body,
            status_code=response.status_code,
            headers=headers,
        )

    @classmethod
    async def _audit(cls, settings, content: str, request_id: str, path: str) -> None:
        try:
            async with _route_client(settings) as client:
                decision = await cls._decide(client, settings, content, "input", request_id,
                                             quiet=True, log_warn=False)
        except GuardrailUnavailable as exc:
            _count(path, "input", "skipped_audit", exc.reason)
            return
        _count_decision(path, "input", decision)
        _log_unsafe(decision, request_id, path)

    @staticmethod
    async def _decide(
        client: httpx.AsyncClient,
        settings,
        content: str,
        direction: str,
        request_id: str,
        *,
        quiet: bool = False,
        log_warn: bool = True,
    ) -> dict[str, Any] | None:
        """Module 23's decision for `content` (its DecideResponse dict, validated), or None when
        there is nothing to check. Raises GuardrailUnavailable when the call gives no usable
        decision -- the caller applies the outage policy (`_on_unavailable`); a failure is never
        read as allow. `quiet` logs the failure at DEBUG here (audit mode, where the counter is
        the signal); `log_warn=False` leaves logging a `warn` decision to the caller."""
        if not content or not content.strip():
            return None
        try:
            url = f"{settings.guardrail_url.rstrip('/')}/guardrail/policy/decide"
            body = {"content": content, "direction": direction, "module": "13", "request_id": request_id}
            # CF-3 / GRD-X2: as svc-13-api-gateway (Bearer, one fresh-token retry on 401).
            resp = await service_identity.send_with_service_auth(
                lambda headers: client.post(url, json=body, headers=headers))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("[guardrail] POST %s (%s) -> HTTP %s", url,
                             "Bearer attached" if service_identity.client_secret() else "no service credentials",
                             getattr(resp, "status_code", "?"))
            resp.raise_for_status()
            result = _validated_decision(resp.json())
        except httpx.TimeoutException as exc:
            failure = GuardrailUnavailable("timeout", str(exc) or type(exc).__name__)
        except httpx.HTTPStatusError as exc:
            failure = GuardrailUnavailable("http_status", f"HTTP {exc.response.status_code}")
        except httpx.HTTPError as exc:
            failure = GuardrailUnavailable("unreachable", str(exc) or type(exc).__name__)
        except ValueError as exc:  # not JSON, or not a usable decision
            failure = GuardrailUnavailable("malformed", str(exc))
        else:
            failure = None
        if failure is not None:
            if quiet:
                logger.debug("[guardrail] %s check failed: %s", direction, failure)
            raise failure

        if log_warn and result["decision"] == "warn":
            logger.warning("[guardrail] %s flagged (warn), passing through: request_id=%s reason=%s",
                           direction, request_id, result.get("reason"))
        return result
