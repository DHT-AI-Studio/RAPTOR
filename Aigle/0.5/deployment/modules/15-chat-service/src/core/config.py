"""Chat Service configuration."""
from __future__ import annotations

import logging

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    # Service
    API_PORT: int = 8021

    # LLM -- goes through module 07 (ai-lifecycle-api)'s /v1/chat/completions,
    # not the Ollama daemon directly (see chat_service.py's ChatOpenAI init).
    # Needs the /v1 suffix, same as any other OpenAI-compatible base_url.
    LLM_BASE_URL: str = "http://raptor-ai-lifecycle-api:8010/v1"
    # Guardrail (module 23, GB-7/GB-12): docker-compose points LLM_BASE_URL at
    # module 23's OpenAI-compatible proxy; LLM_FALLBACK_BASE_URL is the direct
    # upstream it relays to. When module 23 is unreachable or its check fails
    # (503 guardrail_unavailable), GUARDRAIL_FALLBACK_PASSTHROUGH=true calls the
    # fallback directly (logged as an error); false returns the error instead.
    # A policy violation never falls back. Empty LLM_FALLBACK_BASE_URL = no fallback.
    LLM_FALLBACK_BASE_URL: str = "http://raptor-ai-lifecycle-api:8010/v1"
    GUARDRAIL_FALLBACK_PASSTHROUGH: bool = True
    LLM_MODEL: str = "gemma4:12b"
    TEMPERATURE: float = 0.7
    OPENAI_API_KEY: str | None = None  # unused (07 needs no auth); kept for rollback
    # Module 07's /v1/chat/completions accepts num_ctx as an explicit field and
    # threads it into Ollama's native options -- unlike Ollama's own /v1
    # OpenAI-compat layer, which silently ignores it (confirmed live). Default
    # matches LLM_MODEL's own trained context length (check via Ollama's
    # /api/show, model_info.*.context_length) -- update this when LLM_MODEL
    # changes to a model with a different one. Not the same number as the
    # higher LLM_CONTEXT_WINDOW_TOKENS budget below (that's Module 26's own
    # compaction threshold, unrelated to what's actually settable here).
    LLM_NUM_CTX: int = 262144
    # gemma4-family models "think" by default unless this is explicitly
    # false -- see chat_service.py's ChatOpenAI(extra_body=...) init.
    LLM_THINK: bool = False

    # Hybrid Search (module 17) — superseded by Module 25, kept for rollback
    HYBRID_SEARCH_URL: str = "http://raptor-hybridsearch-api:8000"

    # Personal DB Service (module 25) — per-user isolated search (was module 17/20)
    PERSONAL_DB_SERVICE_URL: str = "http://raptor-personal-db-service:8000"

    # Memory Service (module 26) — cross-session memory archive
    CHAT_MEMORY_SERVICE_URL: str = "http://raptor-memory-service:8026"
    MEMORY_REQUEST_TIMEOUT: float = 3.0
    MEMORY_RETRIEVE_TIMEOUT: float = 1.5  # module 26's long-term search takes ~0.5 s; 0.5 dropped every result
    # MV-12 compact_session call: LLM summarization on the Module 26 side can take longer
    COMPACT_REQUEST_TIMEOUT: float = 90.0
    LLM_CONTEXT_WINDOW_TOKENS: int = 128000

    # Redis (conversation memory)
    REDIS_HOST: str = "raptor-redis-standalone"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str | None = None

    # Chat memory
    MEMORY_CONTEXT_WINDOW: int = 5
    MEMORY_TTL: int = 3600

    # Compact context budget: max tokens for context_window before trimming (chars/4)
    COMPACT_CONTEXT_BUDGET: int = 20000

    # Service identity toward module 23 (guardrail). At startup this service creates its own Keycloak
    # client through raptor-keycloak-api (POST /admin/keycloak/client, service account roles on) and
    # keeps the generated secret in SERVICE_AUTH_SECRET_FILE; tokens from GET /admin/keycloak/client/token
    # go to module 23 as Bearer. Leave the admin login empty to skip creation. See
    # services/service_identity.py. The secret below is only an override for a pinned, known secret.
    SERVICE_AUTH_CLIENT_ID: str = "svc-15-chat"
    SERVICE_AUTH_CLIENT_SECRET: str = ""
    SERVICE_AUTH_SECRET_FILE: str = "/app/service-auth/client-secret"
    KEYCLOAK_API_URL: str = "http://raptor-keycloak-api:8800"
    KEYCLOAK_REALM: str = "dhtsolution"
    PERMANENT_MASTER_ADMIN_USER: str = ""
    PERMANENT_ADMIN_PASSWORD: str = ""

    # HTTP client
    REQUEST_TIMEOUT: float = 60.0
    MAX_CONNECTIONS: int = 100
    MAX_KEEPALIVE_CONNECTIONS: int = 20

    # Browser origins allowed to call this service cross-origin, comma-separated
    # ("http://localhost:3000,https://app.example.com"). Empty (default) = none: no CORS headers
    # are sent. A plain string, not list[str], so a comma list works as an env value. "*" is
    # ignored: credentials are allowed for listed origins, and a wildcard cannot go with them.
    CORS_ALLOW_ORIGINS: str = ""


def cors_origins(raw: str) -> list[str]:
    """Parse CORS_ALLOW_ORIGINS: trim, drop empties and duplicates, never return "*"."""
    origins: list[str] = []
    for item in (raw or "").split(","):
        origin = item.strip().rstrip("/")
        if not origin or origin in origins:
            continue
        if origin == "*":
            logger.warning("CORS_ALLOW_ORIGINS: ignoring '*' (credentials are allowed, so list each origin)")
            continue
        origins.append(origin)
    return origins


settings = Settings()
