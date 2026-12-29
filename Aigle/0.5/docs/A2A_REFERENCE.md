# Raptor 0.5 A2A Reference

**Short answer: yes — Agent-to-Agent (A2A) is available and live in Aigle 0.5**, and it runs deeper than the one REST endpoint documented in [`API_REFERENCE.md`](API_REFERENCE.md#rag). This document is the interface definition and user guide for the rest of it: how an external agent discovers Raptor, sends it a task, and gets served — the A2A equivalent of `API_REFERENCE.md`.

Two layers make up "A2A" in this release:

1. **The orchestrator** (Module 21, `agent-protocol`) — a custom JSON-RPC 2.0 dialect (`agent.discover` / `agent.query` / `agent.delegate`), standard A2A message forwarding, agent-card discovery, and a Redis-backed peer-agent registry. Reached through the gateway at `/api/0.5/a2a/*`. Its own port `8030` is bound to `INTERNAL_BIND_IP` (default `127.0.0.1`), so it is reachable directly only from the docker host.
2. **Six specialist sub-agents** — `vector_search_agent`, `keyword_search_agent`, `graphrag_agent`, `tkg_agent`, `reranker_agent`, and `people_search_agent` — each a genuine, independent, spec-compliant A2A server built on the official [`a2a-sdk`](https://pypi.org/project/a2a-sdk/) (`a2a-sdk[http-server]==0.3.26`), each on its own port (52001–52006, bound to `INTERNAL_BIND_IP` like `8030`), each with its own real `AgentCard`. These are what the orchestrator itself calls internally to answer a query or route a delegated task. An A2A client speaks to them exactly the same way: from the docker host on their own ports, or from elsewhere through the gateway's `/api/0.5/a2a/agents/{agent_name}/*` routes.

**Most of this is not in the gateway's Swagger docs.** Every route below except `/api/0.5/a2a/query` is registered with `include_in_schema=False` on Module 13 — it works, but nothing auto-generates docs for it. This file is the only place it's written down.

---

## Table of Contents

- [Getting Started](#getting-started)
- [Agent Discovery — three coexisting conventions](#discovery)
- [The Orchestrator's A2A Surface (Module 21, via `/api/{version}/a2a/*`)](#orchestrator)
  - [JSON-RPC 2.0: `agent.discover` / `agent.query` / `agent.delegate`](#jsonrpc)
  - [Standard A2A message forwarding](#message-forward)
  - [Peer agent registration & discovery](#peer-registry)
  - [Plain REST query (`/query`)](#rest-query)
- [Sub-agent convenience endpoints](#convenience)
- [The Specialist Sub-Agents](#sub-agents)
- [Known limitations — read before you build on this](#limitations)
- [Client examples](#examples)

---

<a id="getting-started"></a>

## Getting Started

**If you just want Raptor to answer a question and don't care about the A2A protocol machinery**, use the REST endpoint already documented in `API_REFERENCE.md`: [`POST /api/0.5/a2a/query`](API_REFERENCE.md#rag). Everything below exists for the case where your caller *is itself an agent* speaking A2A — discovering Raptor's capabilities via an agent card, sending a `message/send`, registering itself as a peer, and so on.

**If your caller is a generic, spec-compliant A2A client** (built on `a2a-sdk` or an equivalent), point it at one of the six specialist sub-agents (see [below](#sub-agents)) rather than the orchestrator — they follow the standard SDK conventions exactly, whereas the orchestrator's own `/.well-known/*` paths use two different, non-standard shapes (see [Agent Discovery](#discovery)).

**If you're building a custom integration and are fine hand-rolling JSON-RPC**, the orchestrator's `agent.query` method (via `/api/0.5/a2a/jsonrpc`) is the simplest single call that runs Raptor's full RAG pipeline and hands back a grounded answer — see [JSON-RPC](#jsonrpc) below. If instead you want one specific sub-agent's own answer without the full pipeline, `agent.delegate` routes a single task to it directly.

All endpoints in this document require the same Bearer JWT as everything in `API_REFERENCE.md` (`POST /api/0.5/sso/login`), except the specialist sub-agents when reached directly on their own ports (52001–52006) — those have no auth layer of their own; they're meant to sit behind the gateway/orchestrator on the internal `raptor` network. Their host ports are bound to `INTERNAL_BIND_IP` (default `127.0.0.1`); if you set it to an externally reachable address, put your own auth in front.

---

<a id="discovery"></a>

## Agent Discovery — three coexisting conventions

Three different `/.well-known/*` shapes exist in this release — know which one you're hitting:

| Path | Served by | Shape |
|---|---|---|
| `/.well-known/agent-card` (no extension) | Gateway (Module 13) and Module 21, each independently | Raptor's own legacy shape: `{id, name, version, description, endpoint, capabilities: [...strings], protocols, authentication}` |
| `/.well-known/agent.json` | Gateway and Module 21, each independently | A closer-to-spec shape: `{name, description, version, url, defaultInputModes, defaultOutputModes, capabilities: {}, skills: [...]}` |
| `/.well-known/agent-card.json` | **Each of the 6 specialist sub-agents** (this is the `a2a-sdk`'s own default path, not something Raptor built) | Full `a2a-sdk` `AgentCard` object |

**The gotcha:** a generic A2A client library doing auto-discovery expects `/.well-known/agent-card.json` — that's the one path the orchestrator and gateway do *not* serve. Pointed at the orchestrator, such a client's auto-discovery will 404. Pointed at any of the six specialist sub-agents, it works exactly as the spec expects. If you need the orchestrator/gateway's capabilities via a generic client, fetch `/.well-known/agent.json` manually rather than relying on SDK auto-discovery.

```bash
# Gateway-level card (describes the whole platform)
curl http://<host>:8012/.well-known/agent.json

# Module 21 orchestrator's own card (same shape; on the docker host only)
curl http://127.0.0.1:8030/.well-known/agent.json

# A specialist sub-agent's spec-standard card (on the docker host only)
curl http://127.0.0.1:52001/.well-known/agent-card.json
```

---

<a id="orchestrator"></a>

## The Orchestrator's A2A Surface (Module 21, via `/api/{version}/a2a/*`)

Gateway base URL: `http://<host>:8012/api/0.5/a2a` (also reachable at `/api/0.3/a2a/*` via the legacy-alias middleware, which rewrites to the canonical path and marks the response deprecated). Module 21's own port `8030` is bound to `INTERNAL_BIND_IP` (default `127.0.0.1`): other machines must go through the gateway, which is where the JWT and the `a2a-admin` role are checked.

<a id="jsonrpc"></a>

### JSON-RPC 2.0: `agent.discover` / `agent.query` / `agent.delegate`

`POST /api/0.5/a2a/jsonrpc`

Standard JSON-RPC 2.0 envelope (`{"jsonrpc": "2.0", "id": ..., "method": ..., "params": {...}}`), three supported methods:

| Method | Params | What it does |
|---|---|---|
| `agent.discover` | `{}` | Returns the orchestrator's own agent card (same shape as `/.well-known/agent-card`) |
| `agent.query` | `{"query": "...", "top_k": 5}` | Runs the **full RAG pipeline** (same as `/query` mode=direct) and returns an `OrchestratorResult` |
| `agent.delegate` | `{"task": "...", "payload": {...}, "target_agent_id": "..."}` | Routes a single task straight to one of the six sub-agents and returns its real result — **no longer a stub** (see [Known limitations](#limitations) for what it still doesn't do) |

When the Guardrail integration is enabled (active only when `GUARDRAIL_URL` is set — platform-wide default, see the root `.env.example` — and `A2A_GUARDRAIL_ENABLED` isn't explicitly set to `false`; the latter has no `.env.example` entry of its own anywhere in the repo, it's a pydantic-settings default only), `/a2a/jsonrpc` screens `agent.query` and `agent.delegate` through module 23 before routing: the gate reads screenable text from `agent.query`'s `params.query`, from `agent.delegate`'s `params.task`/`params.payload` (either a bare string, or a dict whose own `query` field is read — every sub-agent request model's primary field is named `query`), and from a standard A2A `message.parts[]` envelope where present. `allow`/`warn` pass through unchanged (`warn` is advisory only); `redact` replaces the screened text before routing; `block` short-circuits with `{"jsonrpc": "2.0", "error": {"code": -32600, "message": "Policy violation", "data": {"category": "..."}}, "id": ...}` instead of reaching the pipeline or the target agent; an unreachable Guardrail service fails open (passes through unchanged). Calls from another internal sub-agent skip the gate entirely, to avoid double-screening content the orchestrator already screened once.

**History:** for a stretch of this release, this gate's text-extraction only understood the `message.parts[]` shape, which neither `agent.query` nor `agent.delegate`'s real params ever have — so in practice it screened nothing for either real method, confirmed live against two separate running deployments (one with the platform Guardrail toggle confirmed active via a direct `/chat/completions` block test) before the fix landed. `message/send` was never actually dispatchable on this endpoint either way (always `-32601 Method not found`); the real `message/send` surface is the separate [message-forwarding endpoints](#message-forward), which still have no guardrail screening of their own (see the note there). Two further fixes landed alongside that one: a blocked response's `id` is now passed through unchanged instead of always being stringified (a numeric request id used to come back as a string, breaking strict-equality correlation), and `agent.delegate`'s redact path now follows the same `payload`-else-`task` precedence `DiscoveryService.delegate` itself uses for routing, instead of screening both fields and writing one combined result into both.

```bash
curl -X POST http://<host>:8012/api/0.5/a2a/jsonrpc \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"agent.query","params":{"query":"How does the cooling system work?","top_k":5}}'
```

```json
{"jsonrpc":"2.0","id":1,"result":{"answer":"...","sources":[...],"graph_context":"","chunks_used":3}}
```

`agent.query` accepts an optional `session_id` in `params` to archive the turn via Module 26; if omitted, it falls back to the JSON-RPC request `id` as the session identity — so repeated calls with the same numeric/string `id` share memory, and calls with a fresh `id` (or an explicit `session_id`) don't.

**`agent.delegate`** — `target_agent_id` accepts either a sub-agent's logical name (`vector`, `keyword`, `graphrag`, `tkg`, `reranker`, `people`) or its full card name (`vector_search_agent`, …, `people_search_agent`). `task`/`payload` is validated against that target's own request model (the same models used by [the sub-agents themselves](#sub-agents)) — an invalid shape returns JSON-RPC error `-32602` (`INVALID_PARAMS`) with the pydantic validation detail. An unknown `target_agent_id` returns a normal result with `"status": "rejected"` and the list of valid names, not an error. On success: `{"status": "completed", "task": ..., "target_agent_id": ..., "timestamp": ..., "result": {...}}` — `result` is that sub-agent's own response model (e.g. `SearchResult` for the four search agents and People Search, `GraphResult` for GraphRAG/TKG).

```bash
curl -X POST http://<host>:8012/api/0.5/a2a/jsonrpc \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":2,"method":"agent.delegate","params":{"target_agent_id":"people_search_agent","task":{"query":"find Peter Parker in the video","top_k":5}}}'
```

Errors follow standard JSON-RPC 2.0 codes: `-32601` method not found, `-32602` invalid params (delegate only), `-32603` internal error (with the exception message in `error.data`).

<a id="message-forward"></a>

### Standard A2A message forwarding

`POST /api/0.5/a2a/message?target=<agent_name>` and `POST /api/0.5/a2a/agents/{agent_name}/message` both forward a standard A2A `message/send` envelope to one of the specialist sub-agents (`vector`, `keyword`, `graphrag`, `tkg`, `reranker`, `people`), by proxying the raw request body to that agent's own root endpoint.

```json
{
  "jsonrpc": "2.0",
  "id": "req-1",
  "method": "message/send",
  "params": {
    "message": {
      "role": "user",
      "messageId": "msg-001",
      "parts": [{"type": "text", "text": "{\"query\": \"cooling system\", \"top_k\": 3, \"type\": \"documents\"}"}]
    }
  }
}
```

The `text` part is itself a JSON string matching that sub-agent's own request model (see [The Specialist Sub-Agents](#sub-agents) below) — this is the A2A convention this codebase uses throughout: a plain-text message part carrying a JSON payload, packed/unpacked with `model_dump_json()`/`model_validate_json()` rather than structured message parts.

**This endpoint is a plain proxy with no guardrail screening of its own** — unlike `agent.query`/`agent.delegate` on `/a2a/jsonrpc` (see [above](#jsonrpc)), content forwarded here reaches the target sub-agent unscreened.

**`target` must name one of the six specialist agents.** The endpoint defaults to `"orchestrator"` when no `target` query param or `X-A2A-Target-Agent` header is given, but — see [Known limitations](#limitations) — that default doesn't currently resolve to a working handler. Always pass an explicit target.

<a id="peer-registry"></a>

### Peer agent registration & discovery

A Redis-backed registry (TTL `AGENT_TTL`, default 300s) that external agents can add themselves to, making them visible to anything that lists registered agents:

- **Separate namespaces**: the platform's own card is under `a2a:platform:*`, peers under `a2a:peers:*`; a peer cannot register an id a platform agent uses (`409`).
- **Owner**: the Keycloak `sub` of the caller that registered a card is stored with it. Only that caller can update, delete or heartbeat it (`403` for anyone else). Ownership ends when the entry expires.
- **Who can register**: register, delete and heartbeat require the `a2a-admin` realm role; listing does not. The gateway checks the role before forwarding the request.
- **Endpoint check**: `endpoint` must be `http` or `https`, without credentials, and its host must resolve only to public addresses — private, loopback, link-local, CGNAT and multicast addresses are refused (`422`).
- The listing returns cards only, never the owner's `sub`.

| Endpoint | Method | Description |
|---|---|---|
| `/api/0.5/a2a/agents` | `GET` | List all currently-registered agents (self + any registered peers) |
| `/api/0.5/a2a/agents/register` | `POST` | Register an external peer agent's own card: `{id, name, version, description, endpoint, capabilities: [...], protocols: ["a2a/1.0"]}` |
| `/api/0.5/a2a/agents/{agent_id}` | `DELETE` | Deregister a peer immediately |
| `/api/0.5/a2a/agents/{agent_id}/heartbeat` | `POST` | Renew a peer's TTL — call at roughly `AGENT_TTL × 0.8` seconds |

```bash
curl -X POST http://<host>:8012/api/0.5/a2a/agents/register \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"id": "my-external-agent", "name": "My Agent", "endpoint": "https://my-agent.example.com:9000", "capabilities": ["custom_skill"]}'
```

A registered entry disappears automatically if its owner stops heartbeating — there is no explicit "offline" push, only TTL expiry. This registry is a directory only — see [Known limitations](#limitations): it is not consulted by `agent.delegate`, which only ever routes to the six built-in sub-agents.

<a id="rest-query"></a>

### Plain REST query (`/query`)

Already documented in full in `API_REFERENCE.md` as [`POST /api/0.5/a2a/query`](API_REFERENCE.md#rag) — the same `direct`/`agent`/`tool` modes, the same request/response shape. It's the non-protocol equivalent of `agent.query` above; use it when your caller just wants an HTTP+JSON answer and has no reason to speak A2A/JSON-RPC at all.

---

<a id="convenience"></a>

## Sub-agent convenience endpoints

A second, simpler REST surface for talking to the six sub-agents, independent of the JSON-RPC dialect above. Three of these are proxied through the gateway; the named-URL map is not:

| Endpoint | Method | Through gateway? | Description |
|---|---|---|---|
| `GET /agents` | `GET` | **No — port 8030 only (docker host)** | Named map of every sub-agent's URL, plus `orchestrator` itself |
| `/api/0.5/a2a/agents/cards` | `GET` | Yes | Fetches and returns the live `AgentCard` from every sub-agent in one call |
| `/api/0.5/a2a/agents/{agent_name}/card` | `GET` | Yes | Fetches one sub-agent's `AgentCard` (404 if `agent_name` isn't one of the six) |
| `/api/0.5/a2a/agents/{agent_name}/message` | `POST` | Yes | Same `message/send` forwarding as [above](#message-forward), scoped to one named agent |

These are plain proxies/aggregators — no guardrail screening, no JSON-RPC envelope required beyond the inner `message/send` body `/message` expects.

---

<a id="sub-agents"></a>

## The Specialist Sub-Agents

Six independent `a2a-sdk` servers. Each is directly callable — by the orchestrator (internally, for `mode=direct`/`agent` RAG and for `agent.delegate`), by another Raptor sub-agent, or by any standard A2A client, using the standard `message/send` method with a JSON-string text part matching the request model below. Every result comes back the same way: JSON text in the response message, matching the listed result model.

| Agent | Port | Card `name` | Backs onto |
|---|---|---|---|
| Vector Search | `52001` (`PORT_VECTOR_AGENT`) | `vector_search_agent` | Module 25 `/personal/search/vector` |
| Keyword Search | `52002` (`PORT_KEYWORD_AGENT`) | `keyword_search_agent` | Module 25 `/personal/search/bm25` |
| GraphRAG | `52003` (`PORT_GRAPHRAG_AGENT`) | `graphrag_agent` | Module 25 `/personal/search/graphrag` |
| Temporal KG | `52004` (`PORT_TKG_AGENT`) | `tkg_agent` | Module 25 `/personal/search/tkg` |
| Reranker | `52005` (`PORT_RERANKER_AGENT`) | `reranker_agent` | Module 25 rerank endpoint, falling back to the incoming RRF order |
| People Search | `52006` (`PORT_PEOPLE_AGENT`) | `people_search_agent` | Module 13's `/search/people` (acts as the caller's own user, not `branch_id` — needs `face_detection` GDPR consent) |

All six auto-provision the caller's Module 25 database on first use (`X-Branch-ID`-scoped, via `POST /internal/db/init`) — a provisioning failure doesn't block the call, it just surfaces as whatever the underlying search then returns. People Search is the exception: it calls Module 13 as the end user (using the caller's own bearer token, passed as the request's `auth` field) rather than acting directly on `branch_id`, so it is subject to that user's own `face_detection` consent — without it, it comes back empty rather than erroring.

### Vector Search Agent (`vector_search_agent`, port 52001)

Semantic vector search. Skill id: `vector_search`.

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Search text |
| `top_k` | int | `10` | Max results |
| `type` | string \| string[] | null | `videos`/`audios`/`documents`/`images` |
| `score_threshold` | float | `0.3` | Minimum score to include a hit |
| `branch_id` | string | null | Tenant/user scope (Module 25 database selector) |

```json
{"query": "cooling system", "top_k": 5, "type": "documents"}
```

### Keyword Search Agent (`keyword_search_agent`, port 52002)

BM25 full-text search. Skill id: `keyword_search`. Same fields as Vector Search minus `score_threshold`.

```json
{"query": "error code 404", "top_k": 5, "type": "documents"}
```

### GraphRAG Agent (`graphrag_agent`, port 52003)

Entity/relationship retrieval. Skill id: `graphrag`.

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Natural-language query |
| `entity` | string | null | Seed entity name to focus traversal on |
| `max_depth` | int | `2` | Subgraph expansion depth |
| `score_threshold` | float | `0.3` | Minimum score to include an edge |
| `branch_id` | string | null | Tenant/user scope |

```json
{"query": "how does A relate to B", "max_depth": 2}
```

Result shape (`GraphResult`): `{triples: [{subject, predicate, object, valid_from?, valid_to?}], summary, entity_count, source}`.

### Temporal KG Agent (`tkg_agent`, port 52004)

Same as GraphRAG plus a time window. Skill id: `tkg`.

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Natural-language query about time-ordered events |
| `max_depth` | int | `2` | Subgraph expansion depth |
| `score_threshold` | float | `0.3` | Minimum score |
| `time_start` | string | null | ISO 8601 |
| `time_end` | string | null | ISO 8601 |
| `branch_id` | string | null | Tenant/user scope |

```json
{"query": "events involving entity X", "time_start": "2024-01-01", "max_depth": 2}
```

### Reranker Agent (`reranker_agent`, port 52005)

Re-scores a caller-supplied candidate list — this one doesn't search anything itself, it just reorders results you already have (e.g. from combining the search agents above). Skill id: `rerank`.

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | The original query the candidates were retrieved for |
| `candidates` | array of objects | required | The hits to rerank (any dict shape carrying at least enough for the cross-encoder to score against `query`) |
| `top_k` | int | `5` | How many reranked candidates to return |

```json
{"query": "cooling system", "candidates": [{"...": "..."}], "top_k": 5}
```

### People Search Agent (`people_search_agent`, port 52006)

Finds people the caller has named in their own Module 25 database and the segments they appear in. Skill id: `people_search`.

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Who to look for, as the user themselves named them |
| `top_k` | int | `10` | Max results |
| `branch_id` | string | null | Tenant/user scope — informational only; the real scope is `auth` |
| `auth` | string | null | The end user's own bearer token; forwarded to Module 13's `/search/people` so the call runs as that user, under their own `face_detection` consent |

```json
{"query": "Peter Parker", "top_k": 5}
```

Common result shape for the five search agents (`SearchResult`): `{hits: [{id, doc_id, score, content, metadata, start_time, end_time, asset_path, version_id, storage_uri}], total, source}`.

---

<a id="limitations"></a>

## Known limitations — read before you build on this

- **The message-forwarding endpoints (`/a2a/message`, `/agents/{agent_name}/message`) have no Guardrail screening of their own.** Only `/a2a/jsonrpc`'s `agent.query`/`agent.delegate` are screened (see [JSON-RPC](#jsonrpc)) — content sent through plain message forwarding reaches the target sub-agent unscreened regardless of the platform Guardrail toggle.
- **Peer registration still doesn't feed delegation.** Registering an external agent via `/a2a/agents/register` makes it listable via `/a2a/agents` — `agent.delegate` only ever routes to the six built-in sub-agents (by logical or card name), never to a registered peer. Today the registry is a discovery mechanism only.
- **`/a2a/message`'s default target ("orchestrator") isn't wired to a working endpoint.** The six specialist sub-agents each expose a root `message/send` handler (that's what the standard `a2a-sdk` app gives you), but the orchestrator itself has no equivalent root handler — it has `/a2a/jsonrpc` for its own dialect instead. Always pass an explicit `target=<vector|keyword|graphrag|tkg|reranker|people>` (or the `X-A2A-Target-Agent` header) when using this endpoint.
- **Three incompatible `/.well-known/*` conventions coexist** — see [Agent Discovery](#discovery). A generic client's auto-discovery only works against the six specialist agents, not the orchestrator or gateway.
- **Most of this surface is hidden from the gateway's Swagger UI** (`include_in_schema=False` on every route except `/query`) — this document, not `/docs`, is the source of truth for it.
- **The specialist sub-agents have no auth of their own.** They're designed to live behind the internal `raptor` Docker network; their ports (52001–52006) are published on `INTERNAL_BIND_IP` only (default `127.0.0.1`, the docker host) — put your own access control in front before setting it to an address other machines can reach.
- **People Search depends on end-user consent it cannot grant.** Without `face_detection` GDPR consent on the calling user's account, the agent returns an empty result rather than an error — a caller that always gets zero hits for People Search should check the user's consent state via Module 33 before assuming the feature is broken.

---

<a id="examples"></a>

## Client examples

### Python — calling a specialist sub-agent directly with the official `a2a-sdk`

Adapted directly from Raptor's own internal caller (`deployment/modules/21-agent-protocol/app/pipeline.py::_call_agent`), so this is exactly the pattern the orchestrator itself uses — not a hypothetical.

```python
# pip install "a2a-sdk[http-server]==0.3.26" httpx
import asyncio, json, uuid
import httpx
from a2a.client import A2AClient
from a2a.types import AgentCard, SendMessageRequest, MessageSendParams
from a2a.client.helpers import create_text_message_object

AGENT_URL = "http://127.0.0.1:52001"  # vector_search_agent; run on the docker host (port bound to INTERNAL_BIND_IP)

async def call_vector_agent(query: str, top_k: int = 5) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as client:
        card_resp = await client.get(f"{AGENT_URL}/.well-known/agent-card.json")
        card = AgentCard(**card_resp.json())

        a2a = A2AClient(httpx_client=client, agent_card=card)
        payload = json.dumps({"query": query, "top_k": top_k})
        req = SendMessageRequest(
            id=str(uuid.uuid4()),
            params=MessageSendParams(message=create_text_message_object(content=payload)),
        )
        resp = await a2a.send_message(req)

        # resp.root.result is either a Message (text reply) or a Task (check .history)
        result = resp.root.result
        text = getattr(result, "parts", None)  # Message case: iterate .parts for TextPart
        return json.loads(text[0].root.text) if text else {}

print(asyncio.run(call_vector_agent("cooling system")))
```

### curl — raw JSON-RPC to the orchestrator

```bash
TOKEN=$(curl -s -X POST http://<host>:8012/api/0.5/sso/login -d "username=<user>&password=<pass>" \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['access_token'])")

curl -X POST http://<host>:8012/api/0.5/a2a/jsonrpc \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"agent.query","params":{"query":"Summarize the uploaded report","top_k":5}}'
```

### curl — message/send straight to a specialist sub-agent (bypassing the orchestrator)

Run on the docker host: the sub-agent ports are bound to `INTERNAL_BIND_IP` (default `127.0.0.1`).

```bash
curl -X POST http://127.0.0.1:52002/ -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":"req-1","method":"message/send","params":{
        "message":{"role":"user","messageId":"msg-001",
                   "parts":[{"type":"text","text":"{\"query\": \"error code 404\", \"top_k\": 3}"}]}}}'
```
