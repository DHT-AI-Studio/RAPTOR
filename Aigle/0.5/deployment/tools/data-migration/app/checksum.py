"""Record hashes and per-type digests, computed the same way on both sides.

A record's hash is sha256 over its canonical JSON (sorted keys, no whitespace), after the
transformation the migration applies -- so a source record and its migrated copy hash the same, and
any value the target stores differently (a type coercion, a lost field) shows up as a mismatch.

A digest is order-independent: sha256 over the sorted record hashes. Reconciliation compares the sets
themselves, which also says which records differ.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any


def canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def record_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(record).encode("utf-8")).hexdigest()


def digest(hashes: Iterable[str]) -> str:
    h = hashlib.sha256()
    for item in sorted(hashes):
        h.update(item.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()
