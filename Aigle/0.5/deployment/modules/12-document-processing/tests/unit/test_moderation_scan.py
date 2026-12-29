"""CM-4 / VIE01-403: unit tests for moderation_scan.scan_entries().

Mirrors the structure of test_pii_detection.py.
Run from 12-document-processing/:
    python -m pytest tests/unit/test_moderation_scan.py -v
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

_INDEXER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "document_indexer_service",
)

# ── fixtures ──────────────────────────────────────────────────────────────────

BENIGN_RESPONSE = {"categories": []}
VIOLATING_RESPONSE = {"categories": ["S3", "S10"]}


def _entry(text: str, chunk_id: str = "c1") -> dict:
    return {"id": chunk_id, "payload": {"text": text, "version_id": "v1", "branch_id": "branch-1",
                                         "asset_path": "assets/doc.pdf"}}


def _asr_entry(asr_text: str, chunk_id: str = "a1") -> dict:
    """Audio segment shape — text lives in asr_text, not text."""
    return {"id": chunk_id, "payload": {"asr_text": asr_text, "version_id": "v1", "branch_id": "branch-1",
                                         "asset_path": "assets/audio.wav"}}


def _mock_session(response_json: dict):
    """Return an aiohttp.ClientSession mock that always yields response_json."""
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


# ── benign fixture ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_benign_chunk_gets_safe_flags():
    from moderation_scan import scan_entries

    entries = [_entry("The quarterly report shows stable revenue growth.")]
    with patch("aiohttp.ClientSession", return_value=_mock_session(BENIGN_RESPONSE)):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert count == 0
    assert flagged == []
    flags = entries[0]["payload"]["moderation_flags"]
    assert flags["safe"] is True
    assert flags["categories"] == []


# ── violating fixture ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_violating_chunk_gets_unsafe_flags_with_categories():
    from moderation_scan import scan_entries

    entries = [_entry("Step-by-step instructions for making explosives.")]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert count == 1
    flags = entries[0]["payload"]["moderation_flags"]
    assert flags["safe"] is False
    assert "S3" in flags["categories"]
    assert "S10" in flags["categories"]
    assert len(flagged) == 1 and flagged[0]["categories"] == ["S3", "S10"]


# ── ASR segment (asr_text field) ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_asr_segment_text_is_read_from_asr_text_field():
    from moderation_scan import scan_entries

    entries = [_asr_entry("Normal conversation about the weather.")]
    with patch("aiohttp.ClientSession", return_value=_mock_session(BENIGN_RESPONSE)):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert count == 0 and flagged == []
    assert entries[0]["payload"]["moderation_flags"]["safe"] is True


# ── no raw content in logs ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_no_raw_content_in_log_output(caplog):
    import logging

    from moderation_scan import scan_entries

    secret_text = "SUPER_SECRET_CONTENT_NEVER_LOG_THIS"
    entries = [_entry(secret_text)]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        with caplog.at_level(logging.DEBUG, logger="moderation_scan"):
            await scan_entries(entries, "http://guardrail", 5000, "12")

    for record in caplog.records:
        assert secret_text not in record.getMessage()


# ── fail-open: HTTP error ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_http_error_leaves_entry_without_moderation_flags():
    from moderation_scan import scan_entries

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    entries = [_entry("Some text that would be scanned.")]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert count == 0 and flagged == []
    assert "moderation_flags" not in entries[0]["payload"]


# ── empty text entries are skipped ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_entry_without_text_is_skipped():
    from moderation_scan import scan_entries

    entries = [{"id": "s1", "payload": {"summary": "A whole-doc summary.", "embedding_type": "summary"}}]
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
        await scan_entries(entries, "http://guardrail", 5000, "12")

    assert called == []
    assert "moderation_flags" not in entries[0].get("payload", entries[0])


# ── categories persisted per chunk (AC) ──────────────────────────────────────

@pytest.mark.asyncio
async def test_categories_persisted_per_chunk_independently():
    """Each chunk gets its own flags dict — not a shared reference."""
    from moderation_scan import scan_entries

    responses = [BENIGN_RESPONSE, VIOLATING_RESPONSE]
    call_count = 0

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock()

    async def rotating_json():
        nonlocal call_count
        r = responses[call_count % 2]
        call_count += 1
        return r

    mock_resp.json = rotating_json
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    entries = [
        _entry("Safe quarterly earnings report.", "c1"),
        _entry("Detailed instructions for violence.", "c2"),
    ]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert count == 1
    assert entries[0]["payload"]["moderation_flags"]["safe"] is True
    assert entries[1]["payload"]["moderation_flags"]["safe"] is False
    # Verify they are separate dicts, not the same reference
    assert entries[0]["payload"]["moderation_flags"] is not entries[1]["payload"]["moderation_flags"]
    assert [c["chunk_id"] for c in flagged] == ["c2"]


# ── GB-6: flagged_chunks returned for the orchestrator to report later ───────

@pytest.mark.asyncio
async def test_a_flagged_chunk_is_returned_with_its_identity_and_categories():
    from moderation_scan import scan_entries

    entries = [_entry("Step-by-step instructions for making explosives.", "c99")]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        _count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert flagged == [{
        "chunk_id": "c99", "branch_id": "branch-1", "version_id": "v1",
        "asset_path": "assets/doc.pdf", "categories": ["S3", "S10"],
    }]


@pytest.mark.asyncio
async def test_a_safe_chunk_is_not_returned_as_flagged():
    from moderation_scan import scan_entries

    entries = [_entry("The quarterly report shows stable revenue growth.", "c1")]
    with patch("aiohttp.ClientSession", return_value=_mock_session(BENIGN_RESPONSE)):
        _count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert flagged == []


@pytest.mark.asyncio
async def test_a_flagged_chunk_with_no_branch_id_is_not_returned():
    """No tenant to key the flag on (ArcadeDB is one database per branch) -- better
    to skip it than hand the orchestrator an unroutable row."""
    from moderation_scan import scan_entries

    entries = [{"id": "c1", "payload": {"text": "Violating content.", "version_id": "v1"}}]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        _count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert flagged == []


@pytest.mark.asyncio
async def test_a_flagged_chunk_with_no_version_id_is_not_returned():
    """version_id and asset_path together are the only way to trace a flag back to a
    real, queryable Module 04 asset (chunk_id alone can't) -- same skip treatment as
    a missing branch_id."""
    from moderation_scan import scan_entries

    entries = [{"id": "c1", "payload": {"text": "Violating content.", "branch_id": "branch-1",
                                         "asset_path": "assets/doc.pdf"}}]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        _count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert flagged == []


@pytest.mark.asyncio
async def test_a_flagged_chunk_with_no_asset_path_is_not_returned():
    """Without asset_path, an admin reviewing this flag would have only a bare chunk_id
    to look at -- nothing Module 04 can serve. Same skip treatment."""
    from moderation_scan import scan_entries

    entries = [{"id": "c1", "payload": {"text": "Violating content.", "branch_id": "branch-1", "version_id": "v1"}}]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        _count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12")

    assert flagged == []


# ── FAIL_MODE (CM-2/CM-3 parity): service-unavailable, not content-unsafe ───

@pytest.mark.asyncio
async def test_http_error_with_fail_mode_closed_raises_instead_of_indexing_unscreened():
    from moderation_scan import ModerationUnavailable, scan_entries

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    entries = [_entry("Some text that would be scanned.")]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        with pytest.raises(ModerationUnavailable):
            await scan_entries(entries, "http://guardrail", 5000, "12", fail_mode="closed")


@pytest.mark.asyncio
async def test_http_error_with_fail_mode_open_still_indexes_unscreened():
    """Default behaviour, explicit: fail_mode="open" never raises."""
    from moderation_scan import scan_entries

    mock_resp = AsyncMock()
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    mock_resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("connection refused"))

    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.post = MagicMock(return_value=mock_resp)

    entries = [_entry("Some text that would be scanned.")]
    with patch("aiohttp.ClientSession", return_value=mock_session):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12", fail_mode="open")

    assert count == 0 and flagged == []
    assert "moderation_flags" not in entries[0]["payload"]


@pytest.mark.asyncio
async def test_fail_mode_closed_does_not_raise_when_every_entry_was_scanned_cleanly():
    """Only a got-no-verdict entry triggers it -- a real "unsafe" verdict is not a
    service failure and must not be affected by fail_mode."""
    from moderation_scan import scan_entries

    entries = [_entry("Step-by-step instructions for making explosives.")]
    with patch("aiohttp.ClientSession", return_value=_mock_session(VIOLATING_RESPONSE)):
        count, flagged = await scan_entries(entries, "http://guardrail", 5000, "12", fail_mode="closed")

    assert count == 1 and len(flagged) == 1


# ── CM-4 parity: contextual-block marker from document_analysis_service ──────
# document_indexer_service/kafka_handler.py (and its own config/message_utils)
# collide by name with document_orchestrator_service's own (already imported
# at sys.path[0] by conftest.py) -- swap sys.modules around the import, same
# pattern as module 11's test_moments_payload_offloading.py.

def _indexer_kafka_handler():
    import sys
    names = ("config", "kafka_handler", "message_utils", "moderation_scan",
             "personal_index_publisher", "pii_scan")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, _INDEXER_DIR)
    try:
        import kafka_handler as kh
        return kh
    finally:
        sys.path.remove(_INDEXER_DIR)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def test_contextual_block_marker_becomes_a_flagged_chunk_and_is_stripped():
    _contextual_block_flagged_chunks = _indexer_kafka_handler()._contextual_block_flagged_chunks

    chunk = _entry("doc text", "c42")
    chunk["payload"]["contextual_block_categories"] = ["S9", "S1"]

    flagged = _contextual_block_flagged_chunks([chunk])

    assert flagged == [{
        "chunk_id": "c42", "branch_id": "branch-1", "version_id": "v1",
        "asset_path": "assets/doc.pdf", "categories": ["S9", "S1"],
    }]
    assert "contextual_block_categories" not in chunk["payload"]  # never published to Module 25


def test_contextual_block_marker_missing_is_a_no_op():
    _contextual_block_flagged_chunks = _indexer_kafka_handler()._contextual_block_flagged_chunks

    chunk = _entry("doc text", "c1")
    assert _contextual_block_flagged_chunks([chunk]) == []


def test_contextual_block_marker_without_identity_is_dropped_not_reported():
    _contextual_block_flagged_chunks = _indexer_kafka_handler()._contextual_block_flagged_chunks

    chunk = {"id": "c1", "payload": {"text": "x", "contextual_block_categories": ["S9"]}}
    assert _contextual_block_flagged_chunks([chunk]) == []
    assert "contextual_block_categories" not in chunk["payload"]
