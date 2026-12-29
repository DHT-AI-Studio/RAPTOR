from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    # ─ Shared ─────────────────────────────────────────────────────────────────
    ollama_url: str = Field("")
    request_timeout: float = Field(120.0)
    ollama_keep_alive: int | float = Field(300)
    guard_num_ctx: int = Field(32768)                # Ollama num_ctx for every guard-model call
    log_level: str = Field("INFO")
    # GB-17 / VIE01-245: IANA zone for log timestamps (violation logs included).
    # Applied to os.environ["TZ"] + time.tzset() at startup (app/main.py).
    # docker-compose.yml only passes TZ (from the root .env's TIMEZONE), so TZ
    # is read as a fallback name for the same setting.
    timezone: str = Field("Asia/Taipei", validation_alias=AliasChoices("TIMEZONE", "TZ"))

    # ─ Proxy + confidence-based classifier ─────────────────────────────────────
    proxy_model: str = Field("gemma4:12b")
    proxy_num_ctx: int = Field(262144)               # Ollama num_ctx; same value as the model's other callers
    proxy_mode: str = Field("monitor")               # monitor | enforce
    proxy_confidence_threshold: float = Field(0.7)
    default_model: str = Field("gemma4:31b")

    # ─ OpenAI-compatible guardrail proxy (/v1/*, app/routers/proxy_openai.py) ──
    # Module 07 by default, not Ollama: callers send engine/num_ctx/think, which
    # only module 07's /v1/chat/completions honours.
    proxy_upstream_url: str = Field("http://raptor-ai-lifecycle-api:8010")
    proxy_upstream_timeout: float = Field(120.0)

    # ─ Guard models: Llama-Guard3 / Granite / GPT-OSS ────────────────────────
    guard_model: str = Field("llama-guard3:8b")
    guard_model_2: str = Field("")                   # 空字串 = 不啟用
    guard_model_3: str = Field("")                   # 空字串 = 不啟用
    guard_models: str = Field("")                    # optional open-ended comma-separated list;
                                                       # wins over guard_model/2/3 when set (see active_models)
    guard_conflict_strategy: Literal["strict", "majority", "permissive"] = Field(
        "strict",   # any model unsafe -> unsafe; matches the pre-existing hardcoded behavior
    )

    # ─ Policy storage: module 03's shared PostgreSQL, database "guardrails" ──
    postgres_host: str = Field("raptor-postgres")
    postgres_port: int = Field(5432)
    postgres_user: str = Field("raptor")
    postgres_password: str = Field("")
    postgres_db: str = Field("guardrails")

    # ─ Active-policy cache: module 02's shared Redis (DB 0, "guardrail:" key prefix) ──
    redis_host: str = Field("raptor-redis-standalone")
    redis_port: int = Field(6379)
    redis_password: str = Field("")
    redis_db: int = Field(0)

    # ─ Guardrail global switch (guardrail:enabled in Redis) ───────────────────
    gr_default_enabled: bool = Field(True)

    # ─ Audit (CF-4 audit_events, GRD-X4 / VIE01-354) ──────────────────────────
    # retention_days on every guardrail audit event: how long it is kept.
    guardrail_audit_retention_days: int = Field(90, ge=1)

    # ─ CM-5 (VIE01-408): automated flagging system ────────────────────────────
    kafka_bootstrap: str = Field("kafka-broker1:9092,kafka-broker2:9092,kafka-broker3:9092")
    kafka_moderation_topic: str = Field("moderation.flagged")

    # ── Compat aliases ─────────────────────────────────────────────────────────
    # Backward-compatible property names kept so downstream routers/services
    # can keep calling settings.xxx without needing changes.

    @property
    def active_models(self) -> list[str]:
        if self.guard_models:
            return [m.strip() for m in self.guard_models.split(",") if m.strip()]
        models = [self.guard_model]
        if self.guard_model_2:
            models.append(self.guard_model_2)
        if self.guard_model_3:
            models.append(self.guard_model_3)
        return models

    @property
    def confidence_threshold(self) -> float:
        return self.proxy_confidence_threshold

    @property
    def real_ollama_url(self) -> str:
        return self.ollama_url

    # ─ Service-to-service authentication (CF-3 / GRD-X2) ──────────────────────
    # Callers send `Authorization: Bearer <service token>`; this service validates it by
    # asking raptor-keycloak-api (GET .../admin/keycloak/client/authenticate) and allows the
    # request only on "authenticated": true. Off by default so existing callers keep working;
    # when on, every route except /health, /metrics and the docs is checked.
    service_auth_enabled: bool = Field(False)
    service_auth_verify_url: str = Field("http://raptor-keycloak-api:8800/admin/keycloak/client/authenticate")
    # Optional comma-separated client-id allowlist, e.g. "svc-07-aiml". Empty = any authenticated service.
    service_auth_allowed_clients: str = Field("")
    # Seconds a positive answer is cached (never longer than the token's remaining life).
    service_auth_cache_seconds: float = Field(30.0)
    # Admin routes (/guardrail/policies*, /guardrail/{id}, /guardrail/system/*) additionally need
    # the calling user's token in `X-User-Authorization` (app/core/user_auth.py), verified by
    # raptor-keycloak-api and required to carry ADMIN_ROLE. Active whenever service auth is.
    user_auth_verify_url: str = Field("http://raptor-keycloak-api:8800/admin/keycloak/user/authenticate")
    admin_role: str = Field("guardrail-admin")
    # Services allowed to call admin routes at all. Empty = any authenticated service.
    admin_allowed_clients: str = Field("svc-13-api-gateway")

    @property
    def guardrails_model(self) -> str:
        return self.proxy_model

    @property
    def guardrails_mode(self) -> str:
        return self.proxy_mode


@lru_cache
def get_settings() -> Settings:
    return Settings()
