"""The store classification (inventory.yaml): every v0.4 state store, and what happens to it in v0.5."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DECISIONS = ("migrate", "rebuild", "retain_read_only", "exclude")
SENSITIVITY = ("none", "internal", "personal", "special_category", "credentials")
REQUIRED = ("id", "store", "module", "decision", "owner", "schema", "volume", "sensitivity", "retention",
            "downtime", "rationale")
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "inventory.yaml"


def load(path: Path = DEFAULT_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def problems(doc: dict[str, Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    stores = doc.get("stores") or []
    if not stores:
        return ["no stores"]
    for n, s in enumerate(stores):
        sid = s.get("id") or f"#{n}"
        missing = [f for f in REQUIRED if s.get(f) in (None, "")]
        if missing:
            out.append(f"{sid}: missing {missing}")
        if sid in seen:
            out.append(f"{sid}: listed twice")
        seen.add(sid)
        if s.get("decision") not in DECISIONS:
            out.append(f"{sid}: decision must be one of {DECISIONS}")
        if s.get("sensitivity") not in SENSITIVITY:
            out.append(f"{sid}: sensitivity must be one of {SENSITIVITY}")
        if s.get("decision") in ("migrate", "rebuild") and not s.get("tooling"):
            out.append(f"{sid}: a {s.get('decision')} store needs `tooling` (the command, or the follow-up that adds it)")
    return out


def summary(doc: dict[str, Any]) -> list[str]:
    lines = []
    for d in DECISIONS:
        ids = [s.get("id") or f"#{n}" for n, s in enumerate(doc.get("stores") or []) if s.get("decision") == d]
        lines.append(f"{d:<17} {len(ids):>3}  {', '.join(ids)}")
    return lines
