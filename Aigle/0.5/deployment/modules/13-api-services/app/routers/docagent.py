"""DA-09a — Module 13 authenticated proxy for DocAgent (Module 29).

Forwards all /api/{v}/docagent/* requests to the DocAgent service.
Auth is enforced at the include_router() call in main.py.
"""
from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.core.problem import upstream_problem, upstream_unreachable
from app.middlewares.guardrail import _KNOWN_PATHS, _check_input, _lookup, _read_fields

logger = logging.getLogger(__name__)
router = APIRouter(tags=["DocAgent"])

_PROCESS_CONFIG_KEY = "/docagent/process"
_KNOWN_PATHS.add(_PROCESS_CONFIG_KEY)


async def _docagent_process_guardrail_dependency(
    path: str,
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> None:
    """Input guardrail for POST /docagent/process, only when task=qa -- this router is a
    single catch-all proxy (see proxy_docagent below), so unlike every other guarded route
    there's no dedicated route function to attach @guardrail_route to; this dependency does
    its own path/method/task matching instead. Chained after get_current_user like every
    other guardrail dependency (see app/middlewares/guardrail.py's module docstring)."""
    if path != "process" or request.method != "POST":
        return
    if _PROCESS_CONFIG_KEY not in get_settings().guardrail_routes:
        return
    data = await _read_fields(request)
    if data.get("task") != "qa":
        return
    content = _lookup(data, "options.question")
    if not isinstance(content, str):
        return
    await _check_input(request, _PROCESS_CONFIG_KEY, content)

_DOCAGENT_PATH_PREFIX = "/api/v1/docagent"

# Reply headers not passed back to the caller. httpx has already decoded the body
# (gzip etc.), so Content-Encoding and the upstream Content-Length no longer match
# it -- Starlette sets the right length itself. The rest are hop-by-hop headers.
_DROP_REPLY_HEADERS = {
    "content-encoding", "content-length", "transfer-encoding", "connection",
    "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
    "upgrade", "date", "server",
}


async def _proxy(request: Request, path: str) -> Response:
    settings = get_settings()
    doc_agent_url = getattr(settings, "doc_agent_url",
                            "http://raptor-doc-processing-agent:8290")
    if any(part in {".", ".."} for part in path.split("/")) or "\\" in path:
        raise HTTPException(400, "Invalid docagent path")
    target = f"{doc_agent_url.rstrip('/')}/api/v1/docagent/{quote(path, safe='/')}"

    body = await request.body()

    # Forward all headers except Host
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }

    # A DocAgent task runs an LLM inference call (and, for classify/extract/
    # summarize/compare/qa/parse_table, a Module 12 document-parse step
    # first) -- both routinely slower than request.app.state.http_client's
    # short request_timeout (10s), which every other ordinary proxied route
    # can assume but this one can't. Confirmed live: a real classify call
    # timed out at exactly 10s and, since only httpx.ConnectError was ever
    # caught below, surfaced as an unhandled exception -> a generic 500 with
    # no indication it was a timeout. Dedicated client with the longer
    # upload_timeout instead, same fix as inference.py's own proxy.
    async with httpx.AsyncClient(timeout=settings.upload_timeout) as client:
        try:
            resp = await client.request(
                method=request.method,
                url=target,
                headers=headers,
                content=body,
                params=dict(request.query_params),
            )
        except httpx.RequestError as exc:      # unreachable 503, timeout 504, like every other proxy
            return upstream_unreachable(request, exc)

    if resp.status_code >= 400:                # body logged against the request ID, not returned
        return upstream_problem(request, resp.status_code, resp.content, url=target, headers=resp.headers)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers={k: v for k, v in resp.headers.items() if k.lower() not in _DROP_REPLY_HEADERS},
        media_type=resp.headers.get("content-type"),
    )


async def proxy_docagent(request: Request, path: str = "") -> Response:
    return await _proxy(request, path)


# One route per method, each with its own operation id. A single api_route with
# several methods gives them all the same generated id, which breaks Swagger and
# client generators.
for _method in ("GET", "POST", "PUT", "DELETE", "PATCH"):
    router.add_api_route(
        "/{path:path}",
        proxy_docagent,
        methods=[_method],
        operation_id=f"docagent_proxy_{_method.lower()}",
        dependencies=[Depends(_docagent_process_guardrail_dependency)],
    )
