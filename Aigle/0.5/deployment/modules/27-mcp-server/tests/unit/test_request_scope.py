"""Tool calls see their own HTTP request's bearer and trace context, not the initialize request's."""
from __future__ import annotations

import json

import pytest
from app.context import current_bearer
from app.main import app
from app.mcp_server import mcp
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.propagate import extract
from starlette.testclient import TestClient

HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def _traced(asgi):
    """Attach each request's traceparent, as the FastAPI instrumentation does."""
    async def wrapper(scope, receive, send):
        if scope["type"] != "http":
            return await asgi(scope, receive, send)
        token = otel_context.attach(extract({k.decode(): v.decode() for k, v in scope["headers"]}))
        try:
            await asgi(scope, receive, send)
        finally:
            otel_context.detach(token)
    return wrapper


def _headers(bearer, trace_digit, session=None):
    h = {**HEADERS, "authorization": f"Bearer {bearer}", "traceparent": f"00-{trace_digit * 32}-00000000000000aa-01"}
    return {**h, "mcp-session-id": session} if session else h


def _result(resp):
    for line in resp.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:])["result"]
    return resp.json()["result"]


@pytest.fixture
def probe_tool():
    def scope_probe() -> str:
        span = trace.get_current_span().get_span_context()
        return json.dumps({"bearer": current_bearer.get(None), "trace_id": format(span.trace_id, "032x")})

    mcp.add_tool(scope_probe, name="scope_probe")
    yield
    mcp._tool_manager._tools.pop("scope_probe", None)


def test_tool_call_uses_its_own_request_bearer_and_trace(probe_tool):
    init_params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    with TestClient(_traced(app)) as client:
        init = client.post("/mcp", headers=_headers("init-token", "1"),
                           json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": init_params})
        sid = init.headers["mcp-session-id"]
        client.post("/mcp", headers=_headers("init-token", "1", sid),
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        resp = client.post("/mcp", headers=_headers("call-token", "2", sid),
                           json={"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                 "params": {"name": "scope_probe", "arguments": {}}})
    assert json.loads(_result(resp)["content"][0]["text"]) == {"bearer": "call-token", "trace_id": "2" * 32}
