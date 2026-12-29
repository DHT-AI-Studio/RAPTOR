"""Configuration review: which settings differ between the v0.4 and v0.5 .env files.

Values are never printed -- only key names, and for keys on both sides whether the value is the same.
Secrets are not migrated by this tool at all: v0.5 gets its own (rotate, don't copy), so a secret that
is *equal* on both sides is flagged too.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.logs import CREDENTIAL_NAME, URL_CREDENTIALS

# the log redaction's names (dsn, authorization, cookie, ...) plus the ones only a .env has
_SECRET = re.compile(rf"{CREDENTIAL_NAME.pattern}|_KEY$|PRIVATE", re.IGNORECASE)


def _is_secret(key: str, value: str) -> bool:
    """A secret by its name, or by its value: a URL with a password in it (user:password@ before the host)."""
    return bool(_SECRET.search(key) or URL_CREDENTIALS.search(value))


def parse_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        else:
            value = value.split(" #")[0].strip()
        out[key] = value
    return out


def _h(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def diff(source: dict[str, str], target: dict[str, str]) -> dict[str, list[str]]:
    both = sorted(set(source) & set(target))
    return {
        "only_in_source": sorted(set(source) - set(target)),
        "only_in_target": sorted(set(target) - set(source)),
        "changed": [k for k in both if _h(source[k]) != _h(target[k])],
        "unchanged": [k for k in both if _h(source[k]) == _h(target[k])],
        "secrets_reused": [k for k in both if _is_secret(k, source[k]) and source[k] and _h(source[k]) == _h(target[k])],
    }


def diff_files(source: Path, target: Path) -> dict[str, list[str]]:
    return diff(parse_env(source.read_text(encoding="utf-8")), parse_env(target.read_text(encoding="utf-8")))
