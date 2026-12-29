# Raptor API Gateway

模組 13 — Raptor 平台的對外 API Gateway（`/api/{版本}/*`）。

## API 文件（Swagger UI / ReDoc）

`/docs`（Swagger UI）與 `/redoc`（ReDoc）使用映像檔內的檔案，不依賴 CDN，離線 / 隔離網路也能開啟。檔案位於 `app/static/docs/`，以 `/docs-assets/*` 提供（公開，與 `/docs` 相同）。版本固定為 swagger-ui-dist 5.35.1 與 redoc 2.5.4；版本、SHA-256 與升級步驟見 `app/static/docs/VENDOR.md`，請勿手動修改這些檔案。ReDoc 頁尾有一個選用的 Redocly logo 圖片（`cdn.redoc.ly`），離線時會自動隱藏，不影響使用。

## 舊版 API 路徑（`/api/0.3`、`/api/0.4`）

目前的版本由 `GATEWAY_API_VERSION` 決定（預設 `0.5`，路徑為 `/api/0.5/*`）。`LegacyApiAliasMiddleware`（`app/middlewares/legacy_api_alias.py`）在路由之前把舊版路徑改寫成目前版本，並在回應加上 `Deprecation: true` 與 `Link: <新路徑>; rel="successor-version"`，用戶端可據此找出尚未升級的呼叫：

| 舊路徑 | 改寫的群組 |
|---|---|
| `/api/0.3/*` | 僅 `sso`、`chat`、`search`、`asset`、`processing`、`a2a` |
| `/api/0.4/*` | 全部群組（0.4 是 0.5 之前的正式版本）；gateway 沒有的群組仍回 `404` |

改寫發生在驗證、Guardrail、維護模式寫入凍結與 GDPR 處理限制**之前**，所以這些檢查都作用在改寫後的路徑，舊路徑不會繞過任何一項。新程式請直接使用 `/api/0.5`。

## Guardrail 內容檢查

`GuardrailMiddleware` in `app/middlewares/guardrail.py` sends user input (and, on some routes, the response) to the Guardrail Service (module 23)'s `POST /guardrail/policy/decide`. Every call carries `module="13"` and the request's `X-Request-ID` (generated when absent); non-allow results are written to module 23's audit trail. Every check is counted in `gateway_guardrail_checks_total{route, direction, outcome, reason}` (default Prometheus registry): `outcome` is the decision (allow/warn/redact/block) or `failed_closed` / `skipped_degraded` / `skipped_audit` — this counter, not module 23's coverage matrix, is the evidence that screening actually ran.

### Routes checked

`GATEWAY_GUARDRAIL_ROUTES` covers 11 routes (all `POST /api/{v}/...`):

| Routes | Input checked | Output checked |
|---|---|---|
| `/chat/completions` | last user message | `choices[0].message.content` |
| `/a2a/query` | `question` | `answer` |
| `/chat/chat` | `message` | `response` |
| `/search/hybrid`, `/search/vector`, `/search/bm25`, `/search/tkg`, `/search/graphrag`, `/search/video_search`, `/memory/multimedia/search` | `query` | — |
| `/docagent/process` | `question` inside the `options` form field (a JSON string), only when `task=qa` | — |

The table is adjustable via `GATEWAY_GUARDRAIL_ROUTES` (`{path_prefix: body_field}`, relative to `/api/{v}`, POST only; `a.b` means a nested field). Legacy `/api/0.3/...` and `/api/0.4/...` paths are first rewritten to the canonical path by `LegacyApiAliasMiddleware`, so they are checked too.

### Mode (input checks)

| `GATEWAY_GUARDRAIL_MODE` | Behaviour |
|---|---|
| `strict` (default) | Wait for the check; `block` → `422` with `type` `urn:raptor:error:content_policy_violation` and `policy_id` (first category, e.g. `S1`); `redact` → the checked field is replaced with decide's `redacted_content` |
| `audit` | Check in a background task, never wait or block; unsafe content is logged as one WARNING: `[guardrail] unsafe content: request_id=… path=… category=… decision=…`. Audit never redacts (redaction needs the decision). |

`warn` passes through and is logged as WARNING.

**The output checks are not mode-aware**: on the three chat routes they run whenever `GR_ENABLED=true`, in both modes — `block` → the same `422` `content_policy_violation` reply, `redact` rewrites the response field.

### Outage policy

A Guardrail Service failure is anything that is not a usable decision: unreachable, timeout, non-2xx (including module 23's own 503), or a malformed decision (not JSON / not an object / unknown `decision` / `redact` without `redacted_content` / non-list `categories`). It is never read as `allow`.

| `GATEWAY_GUARDRAIL_ON_FAILURE` | Behaviour |
|---|---|
| `closed` (default) | The request is refused: input checks answer `503` with `type` `urn:raptor:error:guardrail_unavailable` and `reason` (`timeout\|unreachable\|http_status\|malformed`) and the route never runs; output checks do not return the unscreened answer — the same `503` instead |
| `open` | Every guarded route runs in degraded mode: passes unscreened, logged at WARNING ("screening SKIPPED") and counted in `gateway_guardrail_checks_total{outcome="skipped_degraded"}` |

`GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES` (a JSON list of `GATEWAY_GUARDRAIL_ROUTES` keys, default `[]`) opts individual routes into that degraded mode even when `ON_FAILURE=closed` — only where availability matters more than screening.

Audit mode never blocks on input; its failed background checks are counted as `skipped_audit`. The output checks are the exception noted above: not mode-aware, so an outage there follows `ON_FAILURE` even in audit mode.

### Settings

| Variable | Default | Notes |
|---|---|---|
| `GR_ENABLED` | `true` | Master switch. `false` = complete bypass: no calls to module 23, no body read, no extra latency |
| `GUARDRAIL_URL` | `http://raptor-guardrail-service:8026` | Module 23's container-internal address (internal port 8026, not the host-published 8023) |
| `GUARDRAIL_TIMEOUT` | `20.0` | Timeout (seconds) for calls to module 23 |
| `GATEWAY_GUARDRAIL_MODE` | `strict` | `audit` or `strict`, see above |
| `GATEWAY_GUARDRAIL_ROUTES` | the 11 routes above | JSON route table, see above |
| `GATEWAY_GUARDRAIL_ON_FAILURE` | `closed` | Outage policy, see above |
| `GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES` | `[]` | Degraded-mode routes, see above |

### Internal requests

- **`X-Internal: true`**: requests with this header skip every check. The header is stripped from external requests by the outermost `IngressHeaderStripMiddleware`, so clients cannot use it to bypass screening.

## Real-time Audio Proxy

Module 13 proxies both ticket issuance and WebSocket audio streaming to Module 34 (`GATEWAY_REALTIME_AUDIO_URL`, default `http://raptor-realtime-audio:8034`):

- **`POST /api/{v}/audio/session/token`**: forwards to Module 34's `POST /audio/session/token` through the gateway's standard HTTP stack (Keycloak JWT + Module 06 UMA check, per-user rate limit, GDPR `ProcessingRestrictionMiddleware`, and access logging). Requires `/api/{v}/audio/*` in Module 06's `raptor:inference:resource` (applied via `06-authentication/app/sync_resources.py --apply`).
- **`ws://gateway:8012/api/{v}/audio/stream?token={ws_ticket}`**: proxies WebSocket connections to Module 34's `/audio/stream`, preserving all query parameters (`token`, `session_id` for session resume).
  - **Pre-Upgrade ticket validation**: checks `rt:ws_ticket:{token}` in the shared Redis before completing the Upgrade handshake (missing / expired / invalid → HTTP `401`; Redis unreachable → HTTP `503`). The gateway does **not** consume the ticket; Module 34 atomically consumes it after its own concurrency check.
  - **Unbuffered bidirectional forwarding**: forwards both binary audio frames and JSON text frames directly without buffering or per-message compression, with 20 s upstream WebSocket keepalive pings (in addition to Module 34's application-level `PING`/`PONG`).
  - **Forwarding headers**: sets `X-Real-IP` (matching `client_ip`: last `X-Forwarded-For` value else peer IP; client-supplied `X-Real-IP` is ignored) and `X-Forwarded-For` on the upstream handshake; spoofed identity / internal headers are stripped at ingress by `IngressHeaderStripMiddleware`.
  - **Close propagation**: disconnection or close from either side cleanly closes the other side with the close code and reason preserved.
  - **Reverse-proxy deployment note**: on hosts published through an external reverse proxy, that proxy must forward `Upgrade` and `Connection` headers for `/api/{v}/audio/stream` (Module 06's `raptor-tls-proxy` already does this).
