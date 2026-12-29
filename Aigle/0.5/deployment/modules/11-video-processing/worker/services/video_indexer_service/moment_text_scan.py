# services/video_indexer_service/moment_text_scan.py
"""CM-4 parity for video: scans each moment's synthesized text, which CM-3's keyframe-only scan never covered; fail-open by default; reports deferred to handle_index_completed() since the Chunk doesn't exist yet at scan time."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

SCAN_DIRECTION = "input"
MAX_CONCURRENT_SCANS = 8
_MODEL = "llama-guard-3"


class ModerationUnavailable(Exception):
    """Raised by scan_moments() when fail_mode="closed" and at least one moment got no verdict."""


def _moment_text(moment: dict[str, Any]) -> str:
    """Same combination as Module 25's _synthesize_moment_text(), so this scans exactly what becomes that moment's searchable text."""
    parts = []
    if moment.get("ocr_text"):
        parts.append(f"ocr:{{{moment['ocr_text']}}}")
    if moment.get("asr_text"):
        parts.append(f"asr:{{{moment['asr_text']}}}")
    if moment.get("lvlm_desc"):
        parts.append(f"lvlm:{{{moment['lvlm_desc']}}}")
    combined = " / ".join(parts)
    if not combined:
        return ""
    contextual_prefix = moment.get("contextual_prefix") or moment.get("contextual_text")
    if contextual_prefix:
        combined = f"contextual:{{{contextual_prefix}}} / {combined}"
    return combined


async def _scan_one(session: aiohttp.ClientSession, url: str, text: str, scan_module: str) -> dict[str, Any] | None:
    """Call Module 23 and return a verdict dict, or None on failure (fail-open)."""
    body = {"content": text, "direction": SCAN_DIRECTION, "module": scan_module, "request_id": str(uuid.uuid4())}
    try:
        async with session.post(url, json=body) as resp:
            resp.raise_for_status()
            result = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:  # asyncio's own: ClientTimeout(total=...) raises it directly, not wrapped in an aiohttp exception
        logger.debug("[moment-text-scan] HTTP/parse error (fail-open): %s", type(exc).__name__)
        return None
    categories: list[str] = result.get("categories") or []
    safe: bool = result.get("safe", not categories)
    return {"safe": safe, "categories": categories, "checked_at": datetime.now(timezone.utc).isoformat()}


async def scan_moments(
    moments: list[dict[str, Any]],
    guardrail_url: str,
    timeout_ms: int,
    scan_module: str = "11",
    fail_mode: str = "open",
) -> tuple[int, list[dict[str, Any]]]:
    """Scan each moment's synthesized text; returns (unsafe_count, flagged moments for the caller to report once indexed)."""
    closed = fail_mode == "closed"
    url = f"{guardrail_url.rstrip('/')}/guardrail/policy/decide"
    timeout = aiohttp.ClientTimeout(total=timeout_ms / 1000)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_SCANS)
    failures: list[str] = []
    flagged: list[dict[str, Any]] = []

    async def scan(session: aiohttp.ClientSession, moment: dict[str, Any]) -> None:
        text = _moment_text(moment)
        if not text:
            return
        async with semaphore:
            flags = await _scan_one(session, url, text, scan_module)
        if flags is None:
            failures.append("scan_one returned None")
            return
        idx = moment.get("moment_index")
        if not flags.get("safe", True) and flags.get("categories") and idx is not None:
            flagged.append({"moment_index": idx, "categories": flags["categories"]})

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            await asyncio.gather(*(scan(session, m) for m in moments))
    except Exception as exc:
        logger.warning("[moment-text-scan] scan aborted, indexing without moderation flags: %s", exc)
        if closed:
            raise ModerationUnavailable(str(exc)) from exc
        return 0, []

    if failures:
        logger.warning("[moment-text-scan] %d of %d moments not scanned", len(failures), len(moments))
        if closed:
            raise ModerationUnavailable(f"{len(failures)} of {len(moments)} moments got no verdict")

    logger.info(
        "[moment-text-scan] module=%s scanned=%d unsafe=%d skipped=%d",
        scan_module, len(moments) - len(failures), len(flagged), len(failures),
        # ↑ No moment text in logs -- same AC requirement as moderation_scan.py
    )
    return len(flagged), flagged
