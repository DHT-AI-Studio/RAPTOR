"""Logging middleware that emits structured JSON logs for every request."""
from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable

from fastapi import Request
from opentelemetry import trace
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.core.problem import current_request_id

_logger = logging.getLogger("gateway.request")
_PROBE = re.compile(r"^(/api/[^/]+)?/(health(/live|/ready)?|metrics)$")  # probes and scrapes: no access line


_PARAM = re.compile(r"{(\w+)(?::\w+)?}")


def _route_template(request: Request) -> str | None:
    """The matched route's full template; an included router's route.path lacks the router's prefix."""
    path = getattr(request.scope.get("route"), "path", None)
    if not path:
        return None
    params = request.scope.get("path_params") or {}
    suffix = _PARAM.sub(lambda m: str(params.get(m.group(1), m.group(0))), path)
    full = request.url.path
    return full[: len(full) - len(suffix)] + path if full.endswith(suffix) else path


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware that logs request/response metadata in structured form."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Response]) -> Response:
        start_time = time.perf_counter()
        
        # 獲取或生成 correlation_id
        correlation_id = request.headers.get("X-Request-ID")
        if not correlation_id:
            correlation_id = str(uuid.uuid4())
        # 存入 request.state，便於下游使用（error documents' request_id, BF05-17 / VIE01-442）
        request.state.correlation_id = correlation_id
        current_request_id.set(correlation_id)  # for service-layer logs with no Request at hand
        trace.get_current_span().set_attribute("request_id", correlation_id)  # no-op with tracing off
        
        log_context = {
            "request_method": request.method,
            "request_path": request.url.path,
            "correlation_id": correlation_id,
            "client_host": request.client.host if request.client else None,
        }

        try:
            response = await call_next(request)
            # 將 correlation_id 添加到回應 header
            response.headers["X-Request-ID"] = correlation_id
        except Exception:
            duration_ms = (time.perf_counter() - start_time) * 1000
            _logger.exception(
                "request_failed",
                extra={
                    **log_context,
                    "response_time_ms": round(duration_ms, 4),
                },
            )
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        if not _PROBE.search(request.url.path):
            forwarded_for = ", ".join(v.strip() for v in request.headers.getlist("x-forwarded-for")).replace('"', "'")
            # xff is unverified: a caller can send its own; a proxy appends the address it saw as the last value.
            user = getattr(request.state, "user", None)  # the JWT get_current_user verified
            route = _route_template(request)
            _logger.info(
                'access client=%s xff="%s" user=%s "%s %s" %d %.0fms request_id=%s route=%s bytes=%s ua="%s"',
                log_context["client_host"], forwarded_for[:256] or "-",
                (user.get("sub") if isinstance(user, dict) else None) or "-",
                request.method, request.url.path, response.status_code, duration_ms, correlation_id,
                route or "-", response.headers.get("content-length") or "-",
                (request.headers.get("user-agent") or "-").replace('"', "'")[:200],
            )
        return response

