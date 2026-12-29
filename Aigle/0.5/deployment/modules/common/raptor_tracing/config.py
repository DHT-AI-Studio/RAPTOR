"""Settings read from the environment: compose turns tracing on, unset TRACING_ENABLED means off."""
from __future__ import annotations

import os

DEFAULT_ENDPOINT = "http://raptor-tempo:4318/v1/traces"
EXCLUDED_URLS = "health,metrics"


def enabled() -> bool:
    return os.environ.get("TRACING_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def endpoint() -> str:
    return os.environ.get("OTLP_TRACES_ENDPOINT") or DEFAULT_ENDPOINT
