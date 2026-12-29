# Raptor 0.5 MCP Reference

How to talk to Raptor over the [Model Context Protocol](https://modelcontextprotocol.io/) — a different shape of API from [`API_REFERENCE.md`](API_REFERENCE.md)'s plain REST endpoints, documented separately for that reason.

Module 27 (`27-mcp-server`) is the actual MCP server — it exposes Raptor's search/chat/upload/graph capabilities as MCP tools. Module 13's gateway proxies it at `/api/{version}/mcp` so an MCP client never needs to reach module 27 directly.

---

## Two ways to authenticate

**1. Human — Bearer token, same as every other endpoint in `API_REFERENCE.md`.** Works for everything below, including the main protocol endpoint. Fine for testing or a client that already manages its own token lifecycle.

**2. Autonomous agent — register once, then reuse an `agent_token`.** For an agent that runs unattended and can't re-authenticate interactively. A human registers the agent's Keycloak service-account credentials once; the MCP server then refreshes the underlying token itself via `client_credentials`, so the agent never has to log in again. See [Agent registration](#agent-registration) below.

Both go through the gateway. To run module 27 on your own machine instead, launched by your MCP client, see [Running locally over stdio](#running-locally-over-stdio).

---

## The protocol endpoint

### `POST /api/{version}/mcp`

Raw byte-for-byte proxy to Module 27's Streamable HTTP transport. The gateway rejects a call without a bearer token (`401`) and validates a JWT the same way as every other route; an `mcp-agent-*` token is passed through for Module 27 to resolve. Every call needs:

```
Authorization: Bearer <token>
Content-Type: application/json
Accept: application/json, text/event-stream
```

Responses come back as Server-Sent Events (`event: message` / `data: {...}`), whether the body is JSON or streamed — the gateway passes both through unmodified.

### Handshake (live-tested end to end against the real deployment)

**1. `initialize`** — no session header yet; the response carries the session id you'll need for every call after this one.

```bash
TOKEN=$(curl -s -X POST http://<host>:8012/api/0.4/sso/login -d "username=<user>&password=<pass>" \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['access_token'])")

curl -s -D headers.txt -X POST http://<host>:8012/api/0.4/mcp \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{
        "protocolVersion":"2024-11-05","capabilities":{},
        "clientInfo":{"name":"my-client","version":"1.0"}}}'

SESSION=$(grep -i '^mcp-session-id:' headers.txt | cut -d' ' -f2 | tr -d '\r')
```

Real response body:

```
event: message
data: {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"experimental":{},"prompts":{"listChanged":false},"resources":{"subscribe":false,"listChanged":false},"tools":{"listChanged":false}},"serverInfo":{"name":"raptor-mcp","version":"1.29.1"}}}
```

Real response header carrying the session id: `mcp-session-id: 93ef18d70eec46eda7ae2b11615d6e8a`.

**2. `notifications/initialized`** — required handshake step before any other call; every request from here on needs `Mcp-Session-Id`.

```bash
curl -s -X POST http://<host>:8012/api/0.4/mcp \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'
# → HTTP 202, empty body — this is correct, not an error
# (the mcp SDK's own handshake response; not one of Module 13/27's routes)
```

**3. `tools/list`** — discover what's callable.

```bash
curl -s -X POST http://<host>:8012/api/0.4/mcp \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
```

**4. `tools/call`** — invoke one. Real, live-tested example and its actual (trimmed) response:

```bash
curl -s -X POST http://<host>:8012/api/0.4/mcp \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
        "name":"raptor_list_assets","arguments":{"page":1,"page_size":3}}}'
```

```
event: message
data: {"method":"notifications/message","params":{"level":"info","data":"raptor_list_assets: page=1 page_size=3 keyword=None"},"jsonrpc":"2.0"}

event: message
data: {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"{\n  \"total_count\": 8,\n  \"page\": 1,\n  \"commits\": [{\"asset_path\": \"image/jpg/extracted_frame\", \"primary_filename\": \"extracted_frame.jpg\", \"status\": \"active\", ...}]\n}"}]}}
```

A `tools/call` typically streams one or more `notifications/message` progress events before the final `result` event — a client needs to keep reading the SSE stream until it sees the `result` with the matching `id`, not stop at the first event.

---

## Tool catalog

27 tools (counted directly against `deployment/modules/27-mcp-server/app/tools/*.py`'s `@mcp.tool` decorators). Every tool's actual `inputSchema` is authoritative — this table is a quick-reference, not a substitute for calling `tools/list` yourself.

`raptor_trigger_processing` was removed (its target route, `POST /processing/process-file`, doesn't exist on the gateway — `raptor_upload_asset` already triggers processing on upload); the 7 `raptor_memory_*` tools below `raptor_memory_retrieve` cover the gateway's full non-destructive Module 26 memory surface, and the 5 `raptor_temporal_*` tools below `raptor_tkg_query` cover Module 13's `/temporal/*` router (backed by Module 25).

| Tool | Required params | Optional params | What it does |
|---|---|---|---|
| `raptor_search` | `query` | `top_k`, `type`, `speaker`, `source`, `embedding_type` | Hybrid search across all asset types |
| `raptor_search_bm25` | `query` | `top_k`, `type`, `speaker`, `source` | Keyword-only search |
| `raptor_search_vector` | `query` | `top_k`, `type`, `speaker`, `source`, `embedding_type` | Semantic-only search |
| `raptor_video_search` | `query` | `top_k`, `asset_path`, `candidate_multiplier`, `score_threshold` | Video-specific multi-retriever search |
| `raptor_chat` | `message` | `session_id`, `history` | Conversational RAG with memory |
| `raptor_list_assets` | — | `keyword`, `start_date`, `end_date`, `page`, `page_size` | List the caller's uploaded assets |
| `raptor_get_asset_url` | `asset_path`, `version_id` | — | Presigned 24h download URL |
| `raptor_upload_asset` | `filename`, `content_base64` | `content_type`, `archive_ttl_days`, `destroy_ttl_days` | Upload + trigger AI processing |
| `raptor_check_status` | `correlation_id` | `m_type` | Poll async processing status |
| `raptor_graph_query` | `query` | `entity`, `max_depth`, `limit`, `strategy` | GraphRAG entity/relationship query |
| `raptor_tkg_query` | `query` | `time_start`, `time_end`, `max_depth`, `limit`, `match`, `relations`, `certainty`, `sort`, `cursor`, `reference`, `reference_relations`, `as_of` | Temporal knowledge graph query; `sort`, `cursor`, `reference` or `as_of` asks for contract v2, whose result carries each fact's `interval` and `provenance` and the `as_of` used |
| `raptor_temporal_capabilities` | — | — | Report the temporal-reasoning backend's capabilities |
| `raptor_temporal_reason` | `source_version_id` | `recompute` | Read (or queue a recompute of) the stored temporal-reasoning result for an uploaded source |
| `raptor_temporal_ingest` | `content` or `asset_path`+`version_id` | `content_type`, `filename`, `idempotency_key`, `question`, `wait_seconds` | Ingest a source for temporal reasoning; optionally ask a question once it's processed |
| `raptor_temporal_parse` | `text` | `timezone`, `anchor` | Parse a natural-language time expression into a date/time window |
| `raptor_temporal_status` | `source_version_id` | — | Poll a temporal source's ingest/processing status |
| `raptor_a2a_direct` | `question` | `top_k`, `session_id` | Deterministic RAG pipeline (classify → search → rerank → answer) |
| `raptor_a2a_agent` | `question` | `top_k`, `session_id` | Agentic RAG (LLM decides which tools to call) |
| `raptor_query_orchestrate` | `query` | `top_k` | Auto-routed query through the full RAG pipeline |
| `raptor_memory_retrieve` | `query` | `top_k` | Search the caller's Module 26 memory: session history + long-term facts + multimedia, combined |
| `raptor_memory_store` | `text` | `frame_type` (`fact` default / `conversation` / `preference` / `entity`), `session_id` | Write a standalone memory node not tied to a session |
| `raptor_memory_timeline` | — | `page`, `page_size` | Paginated, time-ascending timeline of the caller's turns across all sessions |
| `raptor_memory_multimedia_search` | `query` | `top_k`, `media_type` (`video`/`audio`/`image`) | Search only the caller's indexed video/audio/image memory |
| `raptor_memory_session_summaries` | `session_id` | — | List the summary frames produced by compacting a session |
| `raptor_memory_compact` | — | `session_id`, `trigger`, `context_window`, `custom_instructions` | Summarise a session's older turns to free up context window space |
| `raptor_memory_compact_evaluate` | — | `session_id`, `context_window`, `extra_tokens` | Estimate the token budget a compaction would need, without running it |
| `raptor_memory_archive` | `user_message`, `assistant_response` | `session_id` | Archive one conversation turn into a session |

**Known stale wording:** `raptor_search_bm25`/`raptor_search_vector`'s own descriptions still say "using OpenSearch"/"using Qdrant" — those backends were retired (see root [`README.md`](../README.md#deprecated-modules)); the real backend for all `raptor_search*` tools is Module 25 (ArcadeDB). The descriptions themselves haven't been updated to match — trust this doc and `API_REFERENCE.md`'s [Search](API_REFERENCE.md#search) section over the tool's own text until that's fixed.

---

<a id="agent-registration"></a>

## Agent registration (autonomous agents)

The flow is: register → call a tool with the returned `agent_token` → revoke → a call with the revoked `agent_token` is rejected.

### `POST /api/{version}/mcp/auth/register`

A human's Bearer token registers an agent's Keycloak **confidential client** (service account) credentials — not a username/password pair.

**Server-side prerequisite (added 2026-08-27):** Module 27 encrypts the registered `client_secret` at rest in Redis (Fernet). This requires `MCP_SECRET_ENCRYPTION_KEY` to be set in the deployment's **root** `.env` (module-local `.env` is overridden by root per Module 27's `env_file: [.env, ../.env]` merge order) to a real generated key — `python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. The `.env.example` ships a literal placeholder; leaving it unchanged makes every `register` call fail (a server error; Module 27's log shows `"Fernet key must be 32 url-safe base64-encoded bytes"`).

**Server-side prerequisite:** `client_id` must be in `MCP_AGENT_ALLOWED_CLIENT_IDS` (comma-separated, default-deny — empty disables `register` entirely). A `client_id` not on the list gets `403`. This is deliberate: agent registration is for genuinely autonomous, unattended integrations only, not a way for a person to avoid re-logging in.

**This is not "log in as yourself, but reusable."** `client_credentials` is a client-only grant with no per-user identity — every agent registered against the *same* `client_id` resolves to that Keycloak client's one shared service-account identity, indistinguishable from any other agent using the same `client_id`. If you need per-user personalized results (personal memory, personal search), use your own human Bearer token instead of an `agent_token`.

**Each `client_id` can only be registered by the human who first claimed it.** A later `register` call for the same `client_id` by a *different* Bearer token's identity gets `409 Conflict` — this doesn't fix the shared-identity limitation above, but it does stop two different people from unknowingly ending up sharing one, e.g. by copy-pasting the same `client_id`/`client_secret` from a setup doc. Re-registering with the same identity (token rotation) still works normally. If a `client_id` needs to change hands (e.g. its original owner leaves the team), that's an out-of-band admin action today, not self-service — see `TokenManager`'s `_OWNER_KEY` in `app/services/token_manager.py`. For per-agent isolation, register a **separate** Keycloak `client_id` per distinct integration rather than sharing one across multiple agents/people.

```bash
curl -X POST http://<host>:8012/api/0.4/mcp/auth/register \
  -H "Authorization: Bearer <human_access_token>" -H "Content-Type: application/json" \
  -d '{"client_id": "<keycloak_confidential_client_id>", "client_secret": "<client_secret>"}'
```

Response:

```json
{"agent_token": "<opaque token, Module 27-issued>", "expires_in": 86400}
```

**Errors** (`type` is `urn:raptor:error:<code>`): `400 invalid_client` when the `client_id`/`client_secret` is rejected; `403 client_id_not_allowed` when the `client_id` is not on the allowlist; `409 client_id_registered_by_another_user`; `502`/`503` when Keycloak itself fails or can't be reached (retry later, nothing to fix on your side); `401` only when your own Bearer token is invalid.

Use the returned `agent_token` as `Authorization: Bearer <agent_token>` on the protocol endpoint above — Module 27 resolves it to a real Keycloak token and refreshes it automatically via `client_credentials`, so the agent never needs the human's token again.

### `DELETE /api/{version}/mcp/auth/register/{agent_token}`

Revoke a previously-registered agent (also needs a human Bearer token). Returns `204 No Content`.

---

## Running locally over stdio

Your MCP client (Claude Code, Claude Desktop, ...) can start module 27 as a local child process and talk to it over stdin/stdout. That copy then calls the gateway over HTTP as **your own Keycloak account**: it logs in through `POST /api/{version}/sso/login` and caches the token. Use your own account, never a shared one; every call it makes is yours.

**Setup** (Python 3.10, the version module 27's image uses):

```bash
git clone <this repository>
cd deployment/modules/27-mcp-server
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Settings** (environment variables):

| Variable | Value |
|---|---|
| `MCP_TRANSPORT` | `stdio` (required) |
| `MCP_API_GATEWAY_BASE_URL` | The gateway, e.g. `http://<gateway-host>:8012` (required) |
| `MCP_API_VERSION` | `0.5` |
| `MCP_KEYCLOAK_USERNAME` / `MCP_KEYCLOAK_PASSWORD` | Your own account (required) |
| `PYTHONPATH` | The `27-mcp-server` directory, so `python -m app.stdio_main` resolves from any working directory |

Redis is optional: without it, the token is cached in memory. stdout carries the protocol, so logs go to a file: `MCP_STDIO_LOG_PATH`, default `/tmp/raptor-mcp-stdio.log`.

**Claude Code:**

```bash
claude mcp add raptor \
  -e MCP_TRANSPORT=stdio \
  -e MCP_API_GATEWAY_BASE_URL=http://<gateway-host>:8012 \
  -e MCP_API_VERSION=0.5 \
  -e MCP_KEYCLOAK_USERNAME=<your username> \
  -e MCP_KEYCLOAK_PASSWORD=<your password> \
  -e PYTHONPATH=<repo>/deployment/modules/27-mcp-server \
  -- <repo>/deployment/modules/27-mcp-server/.venv/bin/python -m app.stdio_main
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "raptor": {
      "command": "<repo>/deployment/modules/27-mcp-server/.venv/bin/python",
      "args": ["-m", "app.stdio_main"],
      "env": {
        "MCP_TRANSPORT": "stdio",
        "MCP_API_GATEWAY_BASE_URL": "http://<gateway-host>:8012",
        "MCP_API_VERSION": "0.5",
        "MCP_KEYCLOAK_USERNAME": "<your username>",
        "MCP_KEYCLOAK_PASSWORD": "<your password>",
        "PYTHONPATH": "<repo>/deployment/modules/27-mcp-server"
      }
    }
  }
}
```

The server starts and lists its tools, prompts and resources even when login fails; the first tool call or asset resource read then fails:

| Tool error | Cause |
|---|---|
| `401 Unauthorized` for `.../sso/login` | Wrong username or password |
| `422 Unprocessable Entity` for `.../sso/login` | `MCP_KEYCLOAK_USERNAME` or `MCP_KEYCLOAK_PASSWORD` not set |

These settings hold your password in plain text in the client's config file. On a shared machine, use the gateway's HTTP endpoint with a Bearer token instead.

---

## Notes for client authors

- **Session id is mandatory after `initialize`.** Every call except `initialize` itself needs `Mcp-Session-Id`; omitting it gets rejected.
- **Read past the first SSE event.** `tools/call` on a slow tool (e.g. `raptor_chat`, `raptor_a2a_agent`) emits `notifications/message` progress events before the real `result` — match on `id`, don't stop at the first `data:` line.
- **Timeouts:** the gateway's proxy uses a 150s timeout specifically for this route (`raptor_chat`/`raptor_a2a_agent` can legitimately take up to ~120s) — a client with a shorter timeout will see a connection drop, not a clean error.
- **Check `isError`, don't just parse the content for an `"error"` key.** A failed tool call comes back with `isError: true` and a plain-text message in `content`, e.g. `{"content":[{"type":"text","text":"Error executing tool raptor_list_assets: Unknown or revoked agent_token: ..."}],"isError":true}` (an expired agent_token).
