"""CM-4 parity for video: unit tests for moment_text_scan.scan_moments().

Mirrors test_moderation_scan.py (09/12).
Run from 11-video-processing/:
    python -m pytest tests/unit/test_moment_text_scan.py -v
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

BENIGN_RESPONSE = {"categories": []}
VIOLATING_RESPONSE = {"categories": ["S3", "S10"]}


def _moment(ocr: str = "", asr: str = "", lvlm: str = "", contextual: str = "", idx: int = 0) -> dict:
    m = {"moment_index": idx}
    if ocr:
        m["ocr_text"] = ocr
    if asr:
        m["asr_text"] = asr
    if lvlm:
        m["lvlm_desc"] = lvlm
    if contextual:
        m["contextual_prefix"] = contextual
    return m


def _mock_session(response_json: dict):
    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = AsyncMock(return_value=response_json)

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)
    return mock_session


# ── _moment_text: matches Module 25's _synthesize_moment_text() exactly ──────

def test_moment_text_combines_ocr_asr_lvlm_in_order():
    from moment_text_scan import _moment_text

    text = _moment_text(_moment(ocr="STOP SIGN", asr="hello there", lvlm="a street scene"))
    assert text == "ocr:{STOP SIGN} / asr:{hello there} / lvlm:{a street scene}"


def test_moment_text_prepends_contextual_prefix_only_when_other_content_exists():
    from moment_text_scan import _moment_text

    assert _moment_text(_moment(contextual="earlier scene recap")) == ""
    text = _moment_text(_moment(asr="hello", contextual="earlier scene recap"))
    assert text == "contextual:{earlier scene recap} / asr:{hello}"


def test_moment_text_empty_when_nothing_present():
    from moment_text_scan import _moment_text

    assert _moment_text(_moment()) == ""


# ── scan_moments: benign / violating ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_benign_moment_is_not_flagged():
    from moment_text_scan import scan_moments

    moments = [_moment(asr="The quarterly report shows stable revenue growth.", idx=0)]
    with patch("aiohttp.ClientSession", return_value=_mock_session(BENIGN_RESPONSE)):
        count, flagged = await scan_moments(moments, "http://guardrail", 5000)

    assert count == 0 and flagged == []


@pytest.mark.asyncio
async def test_violating_moment_is_flagged_with_its_index_and_categories():
    from moment_text_scan import scan_moments

    moments = [_moment(lvlm="step-by-step instructions for making explosives", idx=7)]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        count, flagged = await scan_moments(moments, "http://guardrail", 5000)

    assert count == 1
    assert flagged == [{"moment_index": 7, "categories": ["S3", "S10"]}]


@pytest.mark.asyncio
async def test_moment_with_no_text_at_all_is_skipped():
    from moment_text_scan import scan_moments

    called = []

    async def fake_post(*_a, **_kw):
        called.append(1)
        raise AssertionError("should not be called")

    with patch("aiohttp.ClientSession") as mock_cls:
        mock_s = AsyncMock()
        mock_s.__aenter__ = AsyncMock(return_value=mock_s)
        mock_s.__aexit__ = AsyncMock(return_value=False)
        mock_s.post = fake_post
        mock_cls.return_value = mock_s
        count, flagged = await scan_moments([_moment(idx=0)], "http://guardrail", 5000)

    assert called == []
    assert count == 0 and flagged == []


# ── FAIL_MODE (CM-2/CM-3/CM-4 parity) ────────────────────────────────────────

@pytest.mark.asyncio
async def test_http_error_with_fail_mode_closed_raises():
    from moment_text_scan import ModerationUnavailable, scan_moments

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    moments = [_moment(asr="hello", idx=0)]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        with pytest.raises(ModerationUnavailable):
            await scan_moments(moments, "http://guardrail", 5000, fail_mode="closed")


@pytest.mark.asyncio
async def test_http_error_with_fail_mode_open_still_indexes_unscreened():
    from moment_text_scan import scan_moments

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    moments = [_moment(asr="hello", idx=0)]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        count, flagged = await scan_moments(moments, "http://guardrail", 5000, fail_mode="open")

    assert count == 0 and flagged == []


@pytest.mark.asyncio
async def test_asyncio_timeout_is_caught_same_as_a_client_error():
    """Regression: aiohttp.ClientTimeout(total=...) raises asyncio.TimeoutError
    directly, not wrapped in an aiohttp exception -- confirmed this exact gap
    crashed module 10's own text scan live; fixed there and here alike."""
    import asyncio

    from moment_text_scan import scan_moments

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    def _raise(*_a, **_kw):
        raise asyncio.TimeoutError()
    mock_session.post = MagicMock(side_effect=_raise)

    moments = [_moment(asr="hello", idx=0)]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        count, flagged = await scan_moments(moments, "http://guardrail", 5000, fail_mode="open")

    assert count == 0 and flagged == []
