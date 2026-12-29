"""A2A protocol proxy router — Module 13 forwards all A2A traffic to Module 21."""
from __future__ import annotations

import logging
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from pydantic import BaseModel, Field, ValidationError

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings, public_base_url
from app.core.openapi_bodies import json_request_body
from app.core.problem import upstream_problem, upstream_unreachable
from app.middlewares.guardrail import (
    _KNOWN_PATHS,
    _field,
    _parse_json_body,
    _run_input_guardrail,
    _set_field,
)
from app.services.agent_card_service import AgentCardService

_logger   = logging.getLogger(__name__)
_settings = get_settings()
_card_svc = AgentCardService()
_KNOWN_PATHS.add("/a2a/query")

# Two routers: root-level for /.well-known, versioned for everything else
well_known_router = APIRouter()
router            = APIRouter()

# BF05-8: registering, deleting and heartbeating a peer agent card needs this realm role (UMA on
# /a2a/* admits every user). Module 21 also records the caller's sub, sent as X-User-ID below, and
# lets only that sub change the card again.
A2A_ADMIN_ROLE = "a2a-admin"


async def require_a2a_admin(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """get_current_user is cached per request, so the router-level one in app/main.py is reused."""
    roles = (current_user.get("realm_access") or {}).get("roles", [])
    if A2A_ADMIN_ROLE not in roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Requires the {A2A_ADMIN_ROLE} role")
    if not current_user.get("sub"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Token has no subject")
    return current_user


# ── Request models (mirrors Module 21, used by Swagger UI) ───────────────────

class JSONRPCRequest(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id:      Any            = None
    method:  str
    params:  dict[str, Any] = {}

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"jsonrpc": "2.0", "id": 1, "method": "agent.discover", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "agent.query",
                 "params": {"query": "冷卻系統的工作原理？", "top_k": 5}},
            ]
        }
    }


class PeerAgentCard(BaseModel):
    id:           str
    name:         str
    version:      str        = "1.0.0"
    description:  str        = ""
    endpoint:     str
    capabilities: list[str]  = []
    protocols:    list[str]  = ["a2a/1.0"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["冷卻系統的工作原理是什麼？"])
    top_k:    int = Field(5, ge=1, le=50)
    mode:     Literal["direct", "agent", "tool"] = Field(
        "direct",
        description="direct — deterministic pipeline; agent — smolagents CodeAgent; tool — ToolCallingAgent",
    )
    source_version_ids: list[str] | None = Field(
        None, max_length=100,
        description="P21: answer from these sources only (mode=direct); GraphRAG and memory are left out")


class A2AMessageRequest(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id:      Any            = None
    method:  str            = "message/send"
    params:  dict[str, Any] = {}

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "jsonrpc": "2.0",
                "id": "req-1",
                "method": "message/send",
                "params": {
                    "message": {
                        "role": "user",
                        "messageId": "msg-001",
                        "parts": [{"type": "text", "text": "{\"query\": \"冷卻系統\", \"top_k\": 3}"}],
                    }
                },
            }]
        }
    }


# ── Internal proxy helper ─────────────────────────────────────────────────────

async def _proxy(request: Request, upstream_path: str, timeout: float = 60.0,
                 user_sub: str | None = None) -> Response:
    """Forward the request to Module 21 at the given upstream path. user_sub, when given, is sent
    as X-User-ID (the client's own X-User-ID is already stripped at ingress)."""
    base = _settings.agent_protocol_url.rstrip("/")
    url  = f"{base}{upstream_path}"
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "x-user-id")}
    if user_sub:
        headers["X-User-ID"] = user_sub
    body    = await request.body()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.request(
                method=request.method,
                url=url,
                headers=headers,
                params=request.query_params,
                content=body,
            )
    except httpx.RequestError as exc:
        return upstream_unreachable(request, exc)

    if resp.status_code >= 400:                     # body logged against the request ID, not returned
        return upstream_problem(request, resp.status_code, resp.content, url=url, headers=resp.headers)
    # content-encoding too: httpx has already decoded the body, so the upstream
    # Content-Encoding no longer matches it.
    drop = {"content-encoding", "content-length", "transfer-encoding", "connection",
            "keep-alive", "date", "server"}
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers={k: v for k, v in resp.headers.items() if k.lower() not in drop},
    )


# ── /.well-known — root-level, A2A spec requires these paths ─────────────────

# BF05-12: both cards advertise GATEWAY_PUBLIC_URL (request base URL when unset), never an internal
# Docker hostname.
@well_known_router.get("/.well-known/agent-card", include_in_schema=False)
async def agent_card_legacy(request: Request, settings: Settings = Depends(get_settings)):
    return _card_svc.build(public_base_url(str(request.base_url), settings))


@well_known_router.get("/.well-known/agent.json", include_in_schema=False)
async def agent_card_json(request: Request, settings: Settings = Depends(get_settings)):
    s = settings
    return {
        "name":               s.agent_name,
        "description":        "Multimodal RAG + Knowledge Graph platform gateway",
        "version":            "0.5.1",
        "url":                public_base_url(str(request.base_url), s),
        "defaultInputModes":  ["text"],
        "defaultOutputModes": ["text"],
        "capabilities":       {},
        "skills": [{
            "id":          "rag_query",
            "name":        "RAG Query",
            "description": "Full RAG pipeline via agent-protocol backend.",
            "tags":        ["rag", "orchestrator", "multimodal", "graph"],
            "inputModes":  ["text"],
            "outputModes": ["text"],
        }],
    }


# ── Versioned A2A proxy endpoints ─────────────────────────────────────────────
# All routes below are included with prefix /api/{v}/a2a (canonical: /api/0.5/a2a/*).
# Also reachable at /api/0.3/a2a/* and /api/0.4/a2a/* via LegacyApiAliasMiddleware,
# which rewrites to the canonical path and marks the response Deprecated.

@router.post("/jsonrpc", summary="JSON-RPC 2.0 A2A endpoint", tags=["A2A Protocol"], include_in_schema=False)
async def a2a_jsonrpc(body: JSONRPCRequest, request: Request) -> Response:
    return await _proxy(request, "/a2a/jsonrpc")


@router.get("/agents", summary="List registered peer agents", tags=["A2A Protocol"], include_in_schema=False)
async def list_agents(request: Request) -> Response:
    return await _proxy(request, "/a2a/agents")


@router.post("/agents/register", summary="Register an external peer agent", status_code=201, tags=["A2A Protocol"], include_in_schema=False)
async def register_peer(
    body: PeerAgentCard, request: Request, current_user: dict[str, Any] = Depends(require_a2a_admin),
) -> Response:
    return await _proxy(request, "/a2a/agents/register", user_sub=current_user["sub"])


@router.delete("/agents/{agent_id}", summary="Deregister a peer agent", tags=["A2A Protocol"], include_in_schema=False)
async def deregister_peer(
    agent_id: str, request: Request, current_user: dict[str, Any] = Depends(require_a2a_admin),
) -> Response:
    return await _proxy(request, f"/a2a/agents/{agent_id}", user_sub=current_user["sub"])


@router.post("/agents/{agent_id}/heartbeat", summary="Renew peer agent TTL", tags=["A2A Protocol"], include_in_schema=False)
async def peer_heartbeat(
    agent_id: str, request: Request, current_user: dict[str, Any] = Depends(require_a2a_admin),
) -> Response:
    return await _proxy(request, f"/a2a/agents/{agent_id}/heartbeat", user_sub=current_user["sub"])


@router.get("/agents/cards", summary="Fetch AgentCard from every sub-agent", tags=["A2A Protocol"], include_in_schema=False)
async def all_agent_cards(request: Request) -> Response:
    return await _proxy(request, "/agents/cards")


@router.get("/agents/{agent_name}/card", summary="Fetch AgentCard for a single sub-agent", tags=["A2A Protocol"], include_in_schema=False)
async def single_agent_card(agent_name: str, request: Request) -> Response:
    return await _proxy(request, f"/agents/{agent_name}/card")


@router.post("/agents/{agent_name}/message", summary="Forward A2A message to a specific sub-agent", tags=["A2A Protocol"], include_in_schema=False)
async def forward_agent_message(agent_name: str, body: A2AMessageRequest, request: Request) -> Response:
    return await _proxy(request, f"/agents/{agent_name}/message")


async def a2a_query_guardrail_dependency(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """/query's input guardrail (see guardrail.py's _run_input_guardrail), chained after
    get_current_user so an unauthenticated caller's content never reaches the Guardrail
    Service. Lives here, not in guardrail.py, so it can still validate against QueryRequest --
    guardrail.py can't import that without a circular import (this module already imports
    from guardrail.py). Returns a plain dict, not QueryRequest: rag_query() only ever forwards
    the body downstream, never reads it as a typed model, so there is no attribute access to
    preserve once it's validated."""
    body = await _parse_json_body(request)
    try:
        QueryRequest.model_validate(body)
    except ValidationError as exc:
        raise RequestValidationError([{**e, "loc": ("body", *e["loc"])} for e in exc.errors()]) from exc
    return await _run_input_guardrail(request, body, "/a2a/query", _field("question"), _set_field("question"))


@router.post("/query", summary="RAG query — direct / agent / tool mode", tags=["A2A Protocol"],
             openapi_extra=json_request_body(QueryRequest))
async def rag_query(
    request: Request,
    body: dict[str, Any] = Depends(a2a_query_guardrail_dependency),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> Response:
    # Inject X-User-ID / X-Branch-ID so Module 21 can forward them to Module 04
    base = _settings.agent_protocol_url.rstrip("/")
    url  = f"{base}/query"
    # content-length is dropped: forwarding json=body re-serializes it (possibly redacted,
    # possibly different length from what the client originally sent), and content-type is
    # set by json= itself -- the original request's version would conflict with both.
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length", "content-type")}
    user_sub = current_user.get("sub", "")
    headers["X-User-ID"]   = user_sub
    headers["X-Branch-ID"] = user_sub
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.request("POST", url, headers=headers, json=body)
    except httpx.RequestError as exc:
        return upstream_unreachable(request, exc)
    if resp.status_code >= 400:                     # body logged against the request ID, not returned
        return upstream_problem(request, resp.status_code, resp.content, url=url, headers=resp.headers)
    # content-encoding too: httpx has already decoded the body, so the upstream
    # Content-Encoding no longer matches it.
    drop = {"content-encoding", "content-length", "transfer-encoding", "connection",
            "keep-alive", "date", "server"}
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers={k: v for k, v in resp.headers.items() if k.lower() not in drop},
    )


@router.post("/message", summary="Forward A2A message (default: orchestrator; ?target=<name>)", tags=["A2A Protocol"], include_in_schema=False)
async def a2a_message(body: A2AMessageRequest, request: Request, target: str | None = None) -> Response:
    return await _proxy(request, "/a2a/message")
