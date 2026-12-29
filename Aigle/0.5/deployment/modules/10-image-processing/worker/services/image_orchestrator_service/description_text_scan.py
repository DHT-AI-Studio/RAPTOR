# services/image_orchestrator_service/description_text_scan.py
"""CM-4 parity for images: scans the VLM-generated description and the OCR-extracted text, neither covered by CM-2's raw-image scan; fail-open by default; reports deferred to handle_index_completed() since the Source/Chunk doesn't exist yet at scan time."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

SCAN_DIRECTION = "input"
_MODEL = "llama-guard-3"


class ModerationUnavailable(Exception):
    """Raised by scan_description() when fail_mode="closed" and Module 23 gave no usable verdict."""


def enabled() -> bool:
    return os.environ.get("IMAGE_DESCRIPTION_SCAN_ENABLED", "true").strip().lower() == "true"


def fail_closed() -> bool:
    return os.environ.get("IMAGE_DESCRIPTION_SCAN_FAIL_MODE", "open").strip().lower() == "closed"


def default_timeout_ms() -> int:
    return int(os.environ.get("IMAGE_DESCRIPTION_SCAN_TIMEOUT_MS", "20000"))


async def scan_description(
    text: str,
    guardrail_url: str,
    timeout_ms: int,
    fail_mode: str = "open",
    scan_module: str = "10",
) -> dict[str, Any] | None:
    """The verdict, or None (fail_mode="open") when there's nothing to scan or the scan failed; "closed" raises ModerationUnavailable instead."""
    if not text or not text.strip():
        return None
    url = f"{guardrail_url.rstrip('/')}/guardrail/policy/decide"
    body = {"content": text, "direction": SCAN_DIRECTION, "module": scan_module, "request_id": str(uuid.uuid4())}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_ms / 1000)) as session:
            async with session.post(url, json=body) as resp:
                resp.raise_for_status()
                result = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:  # asyncio's own: ClientTimeout(total=...) raises it directly, not wrapped in an aiohttp exception
        reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        logger.warning(f"[description-scan] gave no verdict (fail-{'closed' if fail_mode == 'closed' else 'open'}): {reason}")
        if fail_mode == "closed":
            raise ModerationUnavailable(reason) from exc
        return None

    categories: list[str] = result.get("categories") or []
    safe: bool = result.get("safe", not categories)
    return {"safe": safe, "categories": categories, "model": _MODEL, "checked_at": datetime.now(timezone.utc).isoformat()}
