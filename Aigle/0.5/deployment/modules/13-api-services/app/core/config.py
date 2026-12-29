"""Application configuration utilities."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global application settings loaded from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="GATEWAY_",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    api_version: str = Field(
        "0.5",
        validation_alias="GATEWAY_API_VERSION",
        description="API version prefix used in all route paths (e.g. '0.5' → /api/0.5/...). Shared with Module 27 MCP via the root .env's API_VERSION.",
    )
    log_level: str = Field("INFO", description="Logging level for the gateway.")
    request_timeout: float = Field(
        10.0,
        gt=0,
        description="Default timeout (in seconds) for proxy requests to downstream services.",
    )
    upload_timeout: float = Field(
        300.0,
        gt=0,
        description="Timeout (in seconds) for file upload requests to the asset management service.",
    )

    # ONLY for DEBUG and TESTING, if you want to DEPLOY PLEASE REMOVE "Optional"
    kafka_bootstrap_servers: str = Field(..., description="Comma-separated list of Kafka bootstrap servers.")
    kafka_topics: dict[str, str] = Field(..., description="Mapping of file types to Kafka topics.")

    # Redis 快取配置
    redis_host: str = Field("raptor-redis-standalone", description="Hostname for the Redis cache.")
    redis_port: int = Field(6379, description="Port for the Redis cache.")
    redis_db: int = Field(0, description="Database index for the Redis cache.")
    redis_password: str | None = Field(None, description="Password for the Redis cache.")

    # Hybrid Search 服務 (module 16)
    hybrid_search_url: str = Field(
        "http://raptor-hybridsearch-api:8000",
        description="Base URL of the hybrid search service.",
    )

    # Chat service (module 14)
    chat_service_url: str = Field(
        "http://raptor-chat-service:8021",
        description="Base URL of the chat service (module 14).",
    )

    # Document sync API (module 11)
    document_sync_url: str = Field(
        "http://raptor-document-analysis:8020",
        description="Base URL of the document sync analysis API (module 11).",
    )

    # Image sync API (module 09)
    image_sync_url: str = Field(
        "http://raptor-image-processing:8018",
        description="Base URL of the image sync analysis API (module 09).",
    )

    # Audio sync API (module 08)
    audio_sync_url: str = Field(
        "http://raptor-audio-recognizer:8019",
        description="Base URL of the audio sync transcription API (module 08).",
    )

    # Video frame sync API (module 11)
    video_frame_sync_url: str = Field(
        "http://raptor-video-frame-description:8031",
        description="Base URL of the video frame sync analysis API (module 11).",
    )

    # 效能配置
    max_connections: int = Field(
        100,
        ge=1,
        description="Maximum HTTP connections in httpx pool.",
    )
    max_keepalive_connections: int = Field(
        20,
        ge=1,
        description="Maximum keep-alive HTTP connections in httpx pool.",
    )
    batch_upload_concurrency: int = Field(
        4,
        ge=1,
        le=16,
        description="Max concurrent uploads for batch operations.",
    )
    face_image_presign_concurrency: int = Field(
        16,
        ge=1,
        le=64,
        description="Max concurrent Module 04 presign calls when adding face image URLs to one response.",
    )
    # BF05-23 / VIE01-448: real sliding-window limits (app/core/rate_limiter.py). Every
    # authenticated request counts against rate_limit_per_user_per_minute; a request to a
    # GPU-backed route (rate_limit_gpu_routes) also counts against the much smaller GPU budget.
    rate_limit_per_user_per_minute: int = Field(
        300,
        ge=1,
        description="Per-user limit for every authenticated route, in requests per rolling 60 s "
                    "(sliding window, Redis). 429 with an exact Retry-After above it.",
    )
    rate_limit_gpu_per_user_per_minute: int = Field(
        30,
        ge=0,
        description="Extra per-user limit for GPU-backed routes (rate_limit_gpu_routes), in "
                    "requests per rolling 60 s. 0 turns the GPU budget off.",
    )
    rate_limit_gpu_routes: list[str] = Field(
        [
            "POST /inference/*",
            "POST /chat/chat",
            "POST /chat/completions",
            "POST /a2a/query",
            "POST /a2a/message",
            "POST /a2a/jsonrpc",
            "POST /a2a/agents/*/message",
            "POST /search/*",
            "POST /docagent/*",
            "POST /training/submit",
            "POST /processing/process-file",
            "POST /temporal/parse",
            "POST /temporal/verify",
            "POST /temporal/ingest",
            "POST /temporal/reason/*/recompute",
            "POST /memory/compact/evaluate",
        ],
        description="Routes that count against the GPU budget: \"METHOD /path\" fnmatch patterns "
                    "relative to /api/{version} (`*` also matches `/`). JSON list in "
                    "GATEWAY_RATE_LIMIT_GPU_ROUTES.",
    )
    # What a limit check does when Redis is unreachable -- an explicit choice per budget.
    # open: allow the request (WARNING log + gateway_rate_limit_redis_errors_total{outcome=
    # "allowed"}); closed: refuse with 503 rate_limiter_unavailable. General routes default to
    # open so a Redis blip doesn't take the API down; GPU routes default to closed so it can't
    # turn into unlimited GPU use.
    rate_limit_on_redis_failure: Literal["open", "closed"] = Field(
        "open",
        description="General per-user limit when Redis is unreachable: open (allow, logged and "
                    "counted) or closed (503).",
    )
    rate_limit_gpu_on_redis_failure: Literal["open", "closed"] = Field(
        "closed",
        description="GPU-route limit when Redis is unreachable: closed (503, default) or open "
                    "(allow, logged and counted).",
    )

    # BF05-7 / VIE01-432: model and dataset downloads (model-admin only) pull GBs onto this server,
    # so each admin also gets an hourly budget -- a stolen admin token still can't fill the disk.
    aiml_downloads_per_user_per_hour: int = Field(
        10,
        ge=0,
        description="Model + dataset downloads allowed per user per hour (shared count) before 429. 0 turns the quota off.",
    )
    # BF05-7 / VIE01-432: every user may train their own jobs (VIE01-430), but each job holds a GPU
    # for minutes to hours, so submits get an hourly budget per user.
    training_submits_per_user_per_hour: int = Field(
        5,
        ge=0,
        description="Training jobs a user may submit per hour before 429. 0 turns the quota off.",
    )

    # AI Lifecycle API 服務
    aiml_lifecycle_api_url: str = Field(
        "http://raptor-ai-lifecycle-api:8010",
        description="Base URL of the AI Lifecycle API service."
    )

    # Training Service
    training_service_url: str = Field(
        "http://raptor-training-service:8009/api/v1/training",
        description="Base URL of the training service."
    )
    training_internal_token: str = Field(
        "",
        description="Shared secret presented to Module 16 as X-Internal-Token, alongside the "
                     "caller's branch_id as X-Branch-ID. Empty means training calls fail "
                     "closed rather than silently unauthenticated."
    )

    # Benchmark Service (module 22)
    benchmark_service_url: str = Field(
        "http://raptor-benchmark-service:8000/api/v1",
        description="Base URL of the benchmark service (module 22). Every route except "
                    "/health is mounted under /api/v1 (see app/main.py of module 22), so "
                    "that prefix is baked in here — mirrors training_service_url's pattern.",
    )

    # Authentication Service (Keycloak wrapper, module 06). raptor-keycloak-api is the
    # network alias 06-authentication's docker-compose.yml gives that container on the
    # shared external `raptor` network -- the bare compose service name `keycloak-api`
    # only resolves inside module 06's own compose project, not across modules.
    auth_service_url: str = Field(
        "http://raptor-keycloak-api:8800",
        description="Base URL of the auth service (module 06).",
    )

    # Internal Keycloak URL for JWKS fetch (must be reachable from inside Docker).
    # raptor-keycloak is likewise the real cross-module network alias, not `keycloak`.
    keycloak_url: str = Field(
        "http://raptor-keycloak:8080",
        description="Internal Keycloak base URL used to fetch JWKS (token iss may use external IP).",
    )

    # Externally-reachable Keycloak URL — MUST be set correctly per deployment.
    # Used only for MCP OAuth discovery (see docs/MCP_OAUTH_REQUIREMENTS.md): an
    # MCP client (e.g. Claude Code, running on a user's own machine, outside
    # the raptor Docker network) needs a URL it can actually resolve, unlike
    # keycloak_url above. Matches the KC_HOSTNAME the Keycloak container
    # itself is configured with (see 06-authentication/docker-compose.yml).
    keycloak_public_url: str = Field(
        "http://localhost:8080",
        description="Externally-reachable Keycloak base URL, for MCP OAuth discovery metadata and as the "
                    "base of the expected JWT issuer (Keycloak signs tokens with iss built from its own "
                    "KC_HOSTNAME, i.e. this same public URL, not the internal Docker hostname). "
                    "Must match this deployment's KC_HOSTNAME/HOST_IP.",
    )
    keycloak_realm: str = Field(
        "dhtsolution",
        description="The only realm this gateway trusts. Used to build the expected JWT issuer and the "
                    "JWKS fetch URL -- never read from an incoming token's own iss claim. Also the realm "
                    "/sso/login signs users into.",
    )
    keycloak_client_id: str = Field(
        "raptor",
        description="Expected JWT audience. Must match an audience mapper configured on this client in "
                    "Keycloak (Keycloak's default token shape otherwise only carries aud=account). Also the "
                    "client /sso/login signs users in through.",
    )
    # BF05-3 / VIE01-428: /sso/login no longer takes realm_name or client_id from the caller -- letting
    # callers pick them told them which realms and clients exist and let them log in through any client.
    # Only failed logins count, so normal logins and test scripts never hit these. Behind the TLS proxy
    # every caller shares the proxy's IP (X-Forwarded-For is not trusted, see public_url), so the per-IP
    # limit becomes one shared limit there -- set it to 0 (off) and rely on the per-username one.
    sso_login_ip_failures_per_minute: int = Field(
        20,
        ge=0,
        description="Failed logins allowed per client IP per minute before 429. 0 turns the limit off.",
    )
    sso_login_username_failures_per_minute: int = Field(
        5,
        ge=0,
        description="Failed logins allowed per username per minute before 429. 0 turns the limit off.",
    )
    # The URL clients use to reach this gateway, when that is not what the gateway itself sees -- behind a
    # TLS-terminating proxy (CF-3a) the request arrives as plain http from the proxy, so request.base_url
    # would advertise http://<internal> as the MCP resource and the client would reject the metadata.
    # Set it instead of trusting X-Forwarded-* headers: the proxy's address is not fixed, and trusting
    # every sender would let anyone forge X-Forwarded-For, which feeds the audit log's IP hash.
    public_url: str = Field(
        "",
        description="Externally-reachable base URL of this gateway (e.g. https://raptor.example:8443), for MCP "
                    "OAuth discovery metadata and the A2A agent cards. Empty: derived from the request, as "
                    "before (the gateway logs a warning at startup).",
    )

    # Vision Analysis Service
    vision_service_url: str = Field(
        "http://raptor-temporal-model-service:8000/analyze/video",
        description="Base URL of the vision analysis service."
    )

    # Asset Management Service
    asset_management_url: str = Field(
        "http://raptor-asset-management:8000",
        description="Base URL of the asset management service."
    )

    # Privacy Compliance Service (Module 33, GD-1 / VIE01-246)
    privacy_compliance_url: str = Field(
        "http://raptor-privacy-compliance-service:8033",
        description="Base URL of the GDPR/CCPA erasure orchestrator."
    )
    gdpr_internal_token: str = Field(
        "",
        description="Shared secret presented to Module 33 as X-Internal-Token. "
                     "Empty means /gdpr/* calls fail closed rather than silently unauthenticated."
    )
    # BF05-9: GET /gdpr/erasure/jobs/{job_id} needs no login (the job id is the credential), so it is
    # rate-limited per client address instead. Keyed by the socket address, not X-Forwarded-For (see
    # public_url below); counted in memory per gateway process.
    gdpr_public_job_rate_limit: str = Field(
        "30/minute",
        description="slowapi limit for the public erasure-job status route, per client IP and gateway process. "
                    "Behind a TLS-terminating proxy every client shares the proxy's address.",
    )
    # PRIV-X2: the signed authorization a CCPA authorized agent uploads (a PDF).
    # Module 33 checks the same limit (GD_AGENT_DOCUMENT_MAX_BYTES); keep them equal.
    gdpr_agent_document_max_bytes: int = Field(
        10 * 1024 * 1024, ge=1,
        description="Largest authorization PDF POST /gdpr/authorized-agent accepts, in bytes.",
    )
    gdpr_agent_rate_limit: str = Field(
        "10/hour",
        description="slowapi limit for POST /gdpr/authorized-agent, per client IP and gateway process.",
    )
    # CM-7 / VIE01-410: GET /compliance/report waits for Module 33 to read five
    # tables for the whole period -- longer than an ordinary proxy call.
    compliance_report_timeout: float = Field(
        120.0,
        gt=0,
        description="Timeout (seconds) for GET /compliance/report's call to Module 33.",
    )

    # Write-freeze maintenance mode (VIE01-369): /admin/maintenance/* gated by
    # this token as X-Internal-Token, same pattern as Module 33's own admin
    # router. Called by host-level backup scripts (nfs-freeze-archive.sh),
    # not by any end user.
    # BF05-6 / VIE01-431: the routes are off unless this is set, and the gateway refuses to start
    # with them on and no secret -- an empty secret used to match an empty X-Internal-Token header.
    maintenance_enabled: bool = Field(
        False,
        description="Turns on /admin/maintenance/* (the write-freeze used by Module 01's backup script). "
                    "Off: those routes answer 404. On: internal_admin_token must be set.",
    )
    internal_admin_token: str = Field(
        "",
        description="Shared secret required as X-Internal-Token on /admin/maintenance/*. Required when "
                    "maintenance_enabled is true; an empty secret never matches any request.",
    )

    # BF05-10: Prometheus metrics are served on their own listener, never on the
    # public API port (8012 is published to the host). The compose file does not
    # publish this port, so only containers on the raptor network (Prometheus)
    # can reach it.
    metrics_port: int = Field(
        9012,
        ge=0,
        le=65535,
        description="Internal-only port for Prometheus /metrics (BF05-10). Never publish it. 0 disables the listener.",
    )
    metrics_bind: str = Field(
        "0.0.0.0",
        description="Address the internal metrics listener binds to inside the container.",
    )

    # Agent Protocol Service
    agent_protocol_url: str = Field(
        "http://raptor-agent-protocol:8030",
        description="Base URL of the agent protocol service."
    )

    # Memory Service (Module 26)
    memory_service_url: str = Field(
        "http://raptor-memory-service:8026",
        description="Base URL of the memory service."
    )

    # Personal DB Service (module 25)
    personal_db_url: str = Field(
        "http://raptor-personal-db-service:8000",
        description="Base URL of the personal DB service (module 25). Internal-only — "
                    "it trusts the X-User-ID this gateway sends, so it must not be exposed."
    )

    # Face embedding (module 11's video-face-detection sync API, dev plan v1.4 §4.5)
    face_embed_url: str = Field(
        "http://raptor-video-face-detection:8033",
        description="Base URL of module 11's face-detection sync API (POST /embed-face), "
                    "used to embed a person's seed photo."
    )

    # MCP Server (module 27) — MCP Streamable HTTP transport
    mcp_server_url: str = Field(
        "http://raptor-mcp-server:8027",
        description="Base URL of the MCP server (module 27).",
    )

    inference_service_url: str = Field(
        "http://raptor-inference-service:8035",
        description="Module 35 internal address, proxied at /api/{api_version}/inference.",
    )

    realtime_audio_url: str = Field(
        "http://raptor-realtime-audio:8034",
        description="Module 34 internal address, proxied at /api/{api_version}/audio/stream (WebSocket).",
    )

    # Guardrail Service (module 23) — GB-4 policy checker used by GuardrailMiddleware
    # to intercept /chat/completions and /a2a/query (V04-10). GUARDRAIL_URL /
    # GUARDRAIL_TIMEOUT are the same names module 07's guardrail hook and the root
    # deployment/modules/.env.example already use — reused rather than duplicated.
    # gr_enabled below is THIS module's own on/off switch only — module 07's hook
    # has its own separate GUARDRAIL_ENABLED switch (src/api/guardrail_hook.py),
    # deliberately independent so GUARDRAIL_URL being populated here (which this
    # module needs regardless) can never silently turn 07's hook on too.
    guardrail_url: str = Field(
        "http://raptor-guardrail-service:8026",
        validation_alias=AliasChoices("GUARDRAIL_URL", "GATEWAY_GUARDRAIL_URL"),
        description="Base URL of the Guardrail Service (module 23). Container-to-container "
                    "address on the `raptor` network — port 8026 is what the container listens "
                    "on internally; 8023 (PORT_GUARDRAIL_SERVICE) is only the host-published port "
                    "for out-of-cluster access and must not be used here.",
    )
    gr_enabled: bool = Field(
        True,
        validation_alias=AliasChoices("GR_ENABLED", "GATEWAY_GR_ENABLED"),
        description="Master switch for GuardrailMiddleware. False = complete bypass, "
                    "no calls to the Guardrail Service.",
    )
    guardrail_timeout: float = Field(
        20.0,
        gt=0,
        validation_alias=AliasChoices("GUARDRAIL_TIMEOUT", "GATEWAY_GUARDRAIL_TIMEOUT"),
        description="Timeout (seconds) for calls to the Guardrail Service. What a timeout (or any "
                    "other Guardrail Service failure) does is guardrail_on_failure below.",
    )
    # CF-3 / GRD-X2: this gateway's own service identity toward module 23 (same method as module 07,
    # see app/services/service_identity.py). At startup the gateway creates the Keycloak client through
    # raptor-keycloak-api (auth_service_url, POST /admin/keycloak/client), logging in with the platform
    # admin account, and keeps the generated secret in service_auth_secret_file. GATEWAY_-prefixed on
    # purpose: the shared .env's bare SERVICE_AUTH_CLIENT_ID is module 07's (svc-07-aiml).
    service_auth_client_id: str = Field(
        "svc-13-api-gateway",
        description="Keycloak client id this gateway presents to module 23 (GATEWAY_SERVICE_AUTH_CLIENT_ID).",
    )
    service_auth_client_secret: str = Field(
        "", repr=False,
        description="Optional fixed client secret (GATEWAY_SERVICE_AUTH_CLIENT_SECRET). Empty: the stored "
                    "file, else one is generated (openssl rand -hex 32) and stored there.",
    )
    service_auth_secret_file: str = Field(
        "/app/service-auth/client-secret",
        description="Where the generated client secret is kept (a persistent volume).",
    )
    permanent_master_admin_user: str = Field(
        "",
        validation_alias=AliasChoices("PERMANENT_MASTER_ADMIN_USER", "GATEWAY_PERMANENT_MASTER_ADMIN_USER"),
        description="Keycloak master-realm admin, used only to create the service client. Empty: skip creation.",
    )
    permanent_admin_password: str = Field(
        "", repr=False,
        validation_alias=AliasChoices("PERMANENT_ADMIN_PASSWORD", "GATEWAY_PERMANENT_ADMIN_PASSWORD"),
        description="Password of permanent_master_admin_user. Never logged.",
    )
    guardrail_log_level: str = Field(
        "",
        validation_alias=AliasChoices("GUARDRAIL_LOG_LEVEL", "GATEWAY_GUARDRAIL_LOG_LEVEL"),
        description="Opt-in level (e.g. DEBUG) for the guardrail middleware and service-identity loggers "
                    "only -- the same switch modules 07 and 23 use. Empty: follow log_level.",
    )
    # One shared on/off + strictness control for every input check below -- the three
    # original routes (chat/completions, a2a/query, chat/chat) used to always block
    # regardless of this setting; as of the 2026-11-27 unification they read it like
    # every other route. Changing the default away from "strict" weakens those three
    # too, not just search/docagent -- a deliberate, global decision, not a per-route one.
    guardrail_mode: Literal["audit", "strict"] = Field(
        "strict",
        validation_alias=AliasChoices("GATEWAY_GUARDRAIL_MODE"),
        description="Input-check strictness for every route in guardrail_routes below, including "
                    "chat/completions, a2a/query and chat/chat. audit: check in a background task, "
                    "never wait or block, log unsafe content as WARNING. strict (default): wait for "
                    "the check and answer 422 content_policy_violation on a block. The output "
                    "checks (three chat routes) are not mode-aware: they enforce in either mode.",
    )
    # BF05-14 / VIE01-439: what a check does when the Guardrail Service can't give
    # a usable decision (unreachable, timeout, non-2xx, malformed decision). Explicit, never
    # implicit: "closed" refuses the request (503 guardrail_unavailable) -- the content was not
    # screened, so it is not let through; routes listed in guardrail_fail_open_routes opt into a
    # degraded mode instead (passes unscreened, logged at WARNING and counted in
    # gateway_guardrail_checks_total{outcome="skipped_degraded"}).
    guardrail_on_failure: Literal["closed", "open"] = Field(
        "closed",
        validation_alias=AliasChoices("GATEWAY_GUARDRAIL_ON_FAILURE"),
        description="Outage policy for every strict-mode input check and for the output checks "
                    "(not mode-aware -- they follow this policy in audit mode too). closed "
                    "(default): answer 503 guardrail_unavailable when the Guardrail Service fails. "
                    "open: every route runs in degraded mode (passes unscreened, logged + counted). "
                    "Audit-mode input checks never block; their failed checks are counted as skipped_audit.",
    )
    guardrail_fail_open_routes: list[str] = Field(
        [],
        validation_alias=AliasChoices("GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES"),
        description="guardrail_routes keys (e.g. [\"/search/bm25\"]) where availability is preferred: "
                    "with guardrail_on_failure=closed these alone run in degraded mode (pass "
                    "unscreened on a Guardrail Service failure, logged at WARNING and counted). "
                    "Applies to that route's output check too. JSON list in "
                    "GATEWAY_GUARDRAIL_FAIL_OPEN_ROUTES.",
    )
    guardrail_routes: dict[str, str] = Field(
        {
            "/chat/completions": "messages",
            "/a2a/query": "question",
            "/chat/chat": "message",
            "/search/hybrid": "query",
            "/search/vector": "query",
            "/search/bm25": "query",
            "/search/tkg": "query",
            "/search/graphrag": "query",
            "/search/video_search": "query",
            "/memory/multimedia/search": "query",
            "/docagent/process": "options.question",
        },
        validation_alias=AliasChoices("GATEWAY_GUARDRAIL_ROUTES"),
        description="{path_prefix: body_field} of every route a @guardrail_route(...)-decorated "
                    "endpoint checks (app/middlewares/guardrail.py). Prefixes are relative to "
                    "/api/{api_version}. Removing a path here disables its check entirely -- the "
                    "three original routes (chat/completions, a2a/query, chat/chat) are included, "
                    "not hardcoded on. The body_field value is informational for those three and for "
                    "video_search (each uses its own extractor in code, not a generic dict lookup); "
                    "for the rest it is a real JSON-body or form field, dotted for a nested one -- "
                    "'options.question' reads `question` from the JSON string in the `options` form "
                    "field (DocAgent). /docagent/process is checked only when task=qa. A path with no "
                    "matching @guardrail_route(...) anywhere in the code is inert and logs a WARNING "
                    "at startup (see app/main.py). Set as JSON in GATEWAY_GUARDRAIL_ROUTES.",
    )

    # OpenSearch Bridge Service
    opensearch_bridge_url: str = Field(
        "http://raptor-opensearch-bridge:8840",
        description="Base URL of the OpenSearch bridge service."
    )

    # Graph Service (module 20) — GraphRAG + TKG combined
    graph_service_url: str = Field(
        "http://raptor-graph-service:8843",
        description="Base URL of the Graph Service (module 20)."
    )

    # Query Orchestrator (module 18) — intent classification + signal extraction
    query_orchestrator_url: str = Field(
        "http://raptor-query-orchestrator:8000",
        description="Base URL of the Query Orchestrator service (module 18).",
    )

    # 模型名稱設定
    intent_model: str = Field(
        "gemma4:12b",
        description="Model name used for intent classification in query orchestrator.",
    )
    answer_model: str = Field(
        "gemma4:12b",
        description="Model name used for answer generation in query orchestrator.",
    )
    smolagents_model: str = Field(
        "ollama/gemma4:12b",
        description="LiteLLM model ID for smolagents (e.g. ollama/gemma4:26b).",
    )
    vibevoice_asr_model: str = Field(
        "microsoft/VibeVoice-ASR",
        description="Model name for VibeVoice ASR inference.",
    )
    agent_id: str = Field(
        "raptor-gateway",
        description="Agent Card unique identifier.",
    )
    agent_name: str = Field(
        "Raptor Gateway Agent",
        description="Agent Card display name.",
    )
    doc_agent_url: str = Field(
        "http://raptor-doc-processing-agent:8290",
        description="Base URL of the DocAgent service (module 29).",
    )

    @model_validator(mode="after")
    def _maintenance_needs_a_secret(self) -> Settings:
        if self.maintenance_enabled and not self.internal_admin_token.strip():
            raise ValueError(
                "GATEWAY_MAINTENANCE_ENABLED is true but GATEWAY_INTERNAL_ADMIN_TOKEN is empty -- set the "
                "secret (NFS_BACKUP_GATEWAY_INTERNAL_TOKEN) or turn maintenance off"
            )
        return self


def public_base_url(request_base_url: str, settings: Settings) -> str:
    """The gateway's base URL as clients reach it, for the discovery documents (MCP OAuth metadata,
    A2A agent cards): GATEWAY_PUBLIC_URL when set, else the request's own (BF05-12)."""
    return (settings.public_url.strip() or str(request_base_url)).rstrip("/")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    logging.getLogger(__name__).debug("Application settings initialised")
    return settings
