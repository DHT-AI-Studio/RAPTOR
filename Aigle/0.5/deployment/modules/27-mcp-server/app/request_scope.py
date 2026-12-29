"""Run each MCP request handler with its own HTTP request's bearer and trace context, not initialize's."""
from __future__ import annotations

from app.context import current_bearer
from mcp.server.lowlevel.server import request_ctx

try:
    from opentelemetry import context as otel_context
except ImportError:  # pragma: no cover
    otel_context = None

BEARER_KEY = "raptor.mcp_bearer"
OTEL_KEY = "raptor.otel_context"


def stash(scope: dict, bearer: str | None) -> None:
    scope[BEARER_KEY] = bearer
    if otel_context is not None:
        scope[OTEL_KEY] = otel_context.get_current()


def _scope():
    ctx = request_ctx.get(None)
    return getattr(getattr(ctx, "request", None), "scope", None)


def _wrap(handler):
    async def wrapped(req):
        scope = _scope()
        if not scope or BEARER_KEY not in scope:
            return await handler(req)
        bearer_token = current_bearer.set(scope[BEARER_KEY])
        otel_token = None
        if otel_context is not None and scope.get(OTEL_KEY) is not None:
            otel_token = otel_context.attach(scope[OTEL_KEY])
        try:
            return await handler(req)
        finally:
            if otel_token is not None:
                otel_context.detach(otel_token)
            current_bearer.reset(bearer_token)

    wrapped.__raptor_scoped__ = True
    return wrapped


def bind(server) -> None:
    for req_type, handler in list(server.request_handlers.items()):
        if not getattr(handler, "__raptor_scoped__", False):
            server.request_handlers[req_type] = _wrap(handler)
