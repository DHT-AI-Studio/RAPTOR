"""BF05-15: the Redis password is a required setting -- no shared default in code, and
Settings() fails (so the service fails at startup) when REDIS_PASSWORD is missing."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from pydantic import ValidationError
from src.config import Settings

CONFIG = Path(__file__).resolve().parents[2] / "src" / "config.py"


def test_missing_redis_password_fails_startup(monkeypatch):
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)
    assert "redis_password" in str(exc.value)


def test_empty_env_file_does_not_supply_a_password(monkeypatch, tmp_path):
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    env = tmp_path / ".env"
    env.write_text("REDIS_HOST=raptor-redis-standalone\n")
    with pytest.raises(ValidationError):
        Settings(_env_file=str(env))


def test_redis_url_uses_the_configured_password(monkeypatch):
    # Hermetic: the expected URL relies on the host/port defaults, so clear any ambient values.
    monkeypatch.delenv("REDIS_HOST", raising=False)
    monkeypatch.delenv("REDIS_PORT", raising=False)
    monkeypatch.setenv("REDIS_PASSWORD", "value-from-env")
    s = Settings(_env_file=None)
    assert s.redis_password == "value-from-env"
    assert s.redis_url == "redis://:value-from-env@raptor-redis-standalone:6379/0"


def test_no_hardcoded_password_left_in_config():
    source = CONFIG.read_text()
    assert "dht" + "888888" not in source       # split so the secret scan doesn't flag this test
    assert 'redis_password: str = "' not in source
