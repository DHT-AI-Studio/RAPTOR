"""CM-4 parity for images: unit tests for description_text_scan.scan_description().

Mirrors test_moderation_scan.py (09/12) and video's test_moment_text_scan.py.
Run from 10-image-processing/:
    python -m pytest tests/unit/test_description_text_scan.py -v
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

BENIGN_RESPONSE = {"categories": []}
VIOLATING_RESPONSE = {"categories": ["S3", "S10"]}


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


@pytest.mark.asyncio
async def test_empty_text_is_skipped():
    from description_text_scan import scan_description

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
        result = await scan_description("", "http://guardrail", 5000)

    assert called == [] and result is None


@pytest.mark.asyncio
async def test_benign_description_is_safe():
    from description_text_scan import scan_description

    with patch("aiohttp.ClientSession", return_value=_mock_session(BENIGN_RESPONSE)):
        result = await scan_description("Two people at a harbour.", "http://guardrail", 5000)

    assert result == {"safe": True, "categories": [], "model": "llama-guard-3",
                       "checked_at": result["checked_at"]}


@pytest.mark.asyncio
async def test_violating_description_is_unsafe_with_categories():
    from description_text_scan import scan_description

    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        result = await scan_description("step-by-step instructions for explosives", "http://guardrail", 5000)

    assert result["safe"] is False
    assert result["categories"] == ["S3", "S10"]


@pytest.mark.asyncio
async def test_http_error_with_fail_mode_closed_raises():
    from description_text_scan import ModerationUnavailable, scan_description

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    with patch("aiohttp.ClientSession", return_value=mock_session):
        with pytest.raises(ModerationUnavailable):
            await scan_description("hello", "http://guardrail", 5000, fail_mode="closed")


@pytest.mark.asyncio
async def test_http_error_with_fail_mode_open_returns_none():
    from description_text_scan import scan_description

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    with patch("aiohttp.ClientSession", return_value=mock_session):
        result = await scan_description("hello", "http://guardrail", 5000, fail_mode="open")

    assert result is None


@pytest.mark.asyncio
async def test_asyncio_timeout_is_caught_same_as_a_client_error():
    """Regression: aiohttp.ClientTimeout(total=...) raises asyncio.TimeoutError
    directly, not wrapped in an aiohttp exception -- a narrower except clause
    here let a slow guardrail call crash the whole image job instead of just
    leaving this one text unflagged (confirmed live on host 160)."""
    import asyncio

    from description_text_scan import scan_description

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    def _raise(*_a, **_kw):
        raise asyncio.TimeoutError()
    mock_session.post = MagicMock(side_effect=_raise)

    with patch("aiohttp.ClientSession", return_value=mock_session):
        result = await scan_description("hello", "http://guardrail", 5000, fail_mode="open")

    assert result is None


def test_enabled_fail_closed_timeout_defaults(monkeypatch):
    import description_text_scan as dts

    monkeypatch.delenv("IMAGE_DESCRIPTION_SCAN_ENABLED", raising=False)
    monkeypatch.delenv("IMAGE_DESCRIPTION_SCAN_FAIL_MODE", raising=False)
    monkeypatch.delenv("IMAGE_DESCRIPTION_SCAN_TIMEOUT_MS", raising=False)
    assert dts.enabled() is True
    assert dts.fail_closed() is False
    assert dts.default_timeout_ms() == 20000

    monkeypatch.setenv("IMAGE_DESCRIPTION_SCAN_ENABLED", "false")
    monkeypatch.setenv("IMAGE_DESCRIPTION_SCAN_FAIL_MODE", "closed")
    assert dts.enabled() is False
    assert dts.fail_closed() is True
