"""Structured logs: one JSON object per line, on stderr and in the run's log file.

Logs go to Loki on the v0.4 host (Promtail ships every container's stdout/stderr), so they must carry
no secrets and no user content:
- a field named like a credential, or like record content (text, summary, embedding...), is replaced
  with "<redacted>" whatever its value;
- credentials inside URLs (scheme://user:pass@host) are masked;
- user ids are logged as user_ref(), a short hash -- the report file, which stays with the operator,
  is where the real ids are.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

# credential field names and credentials inside URLs (an empty user too: redis://:pw@host); envdiff.py reuses both
CREDENTIAL_NAME = re.compile(r"pass(word)?|secret|token|authori[sz]ation|cookie|api_?key|dsn|credential", re.IGNORECASE)
_CONTENT = {"text", "summary", "content", "embedding", "reply", "source_sentence", "sentence", "snapshot",
            "before_snapshot_json", "after_snapshot_json", "notes", "reason_text", "row", "record", "props",
            "download_urls", "result"}
URL_CREDENTIALS = re.compile(r"([a-z][a-z0-9+.-]*://)[^/@\s:]*:[^/@\s]*@", re.IGNORECASE)
_MAX = 300


def id_hash(user_id: str) -> str:
    """SHA-256 hex of a user id, as CF-4's raptor_audit.hash_value: what a claim holds instead of a raw sub."""
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def user_ref(user_id: str | None) -> str | None:
    if user_id is None:
        return None
    return "u:" + id_hash(user_id)[:12]


def outcome_level(status: str) -> str:
    """Log level of a store's outcome: anything but a finished run is worth a warning."""
    return "info" if status in ("done", "dry_run", "no_data") else "warning"


def _clean(key: str, value: Any) -> Any:
    if CREDENTIAL_NAME.search(key) or key.lower() in _CONTENT:
        return "<redacted>"
    if isinstance(value, str):
        value = URL_CREDENTIALS.sub(r"\1<redacted>@", value)
        return value if len(value) <= _MAX else value[:_MAX] + "..."
    if isinstance(value, dict):
        return {k: _clean(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(key, v) for v in value[:50]]
    return value


class Log:
    def __init__(self, run_id: str, path: Path | None = None, stream: TextIO | None = None):
        self.run_id = run_id
        self._stream = stream if stream is not None else sys.stderr
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")

    def event(self, event: str, level: str = "info", **fields: Any) -> dict[str, Any]:
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "level": level,
                "run_id": self.run_id, "event": event}
        line.update({k: _clean(k, v) for k, v in fields.items()})
        text = json.dumps(line, ensure_ascii=False, default=str)
        print(text, file=self._stream, flush=True)
        if self._file is not None:
            self._file.write(text + "\n")
            self._file.flush()
        return line

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
