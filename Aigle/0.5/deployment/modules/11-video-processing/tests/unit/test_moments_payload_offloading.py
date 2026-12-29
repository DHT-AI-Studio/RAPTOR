"""VIE01: chunking_moments / contextualized_moments scale with video length and
blew past Kafka's max_request_size when embedded inline (a 113-minute video's
indexer request measured ~1.8MB, over the default 1MB cap) -- silently reported
as a generic UNEXPECTED_ERROR by handle_service_result()'s broad except. Fixed
by writing each list to a file and passing only its path, same pattern already
used for summary_result_path/video_analysis_path/audio_analysis_path.

Covers all three hops: video_orchestrator_service (writes the request-side
files, forwards the response-side path), video_contextualize_service (reads
the request file, writes its own result file), and video_indexer_service
(reads both, cleans both up).

Run from the 11-video-processing/ directory:
    pytest tests/unit/test_moments_payload_offloading.py -v
"""
from __future__ import annotations

import json
import os
import sys

import pytest
from conftest import make_request_message

pytestmark = pytest.mark.asyncio

_SERVICES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "worker", "services")
_CONTEXTUALIZE_DIR = os.path.join(_SERVICES, "video_contextualize_service")
_INDEXER_DIR = os.path.join(_SERVICES, "video_indexer_service")


def _big_moments(n: int) -> list[dict]:
    return [{"moment_index": i, "start_time": float(i * 10), "end_time": float(i * 10 + 10),
              "text": "x" * 500} for i in range(n)]


class FakeRedisState:
    """In-memory stand-in for RedisStateManager (same shape as
    test_video_moderation.py's own, duplicated here to keep this file
    self-contained)."""

    def __init__(self):
        self.states = {}

    def set_state(self, cid, state):
        self.states[cid] = dict(state)
        return True

    def get_state(self, cid):
        s = self.states.get(cid)
        return dict(s) if s is not None else None

    def update_state(self, cid, updates):
        if cid not in self.states:
            return False
        self.states[cid].update(updates)
        return True


# ── video_orchestrator_service: writes files, never embeds the lists inline ──


class FakeProducer:
    def __init__(self):
        self.sent = []

    async def send(self, topic, value):
        self.sent.append((topic, value))


@pytest.fixture
def orch(handler, monkeypatch, tmp_path):
    import config as orch_config
    import kafka_handler as kh

    moments_dir = str(tmp_path / "moments")
    monkeypatch.setattr(orch_config, "MOMENTS_DIR", moments_dir)
    monkeypatch.setattr(kh, "MOMENTS_DIR", moments_dir)
    monkeypatch.setattr(kh, "read_capture_time", lambda path: (None, None))

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps([{"payload": {"embedding_type": "summary", "summary": "s"}}]))

    handler.redis_manager = FakeRedisState()
    handler.redis_manager.set_state("corr-1", {
        "original_message": make_request_message(correlation_id="corr-1"),
        "temp_file_path": str(tmp_path / "x.mp4"),
        "chunking_moments": _big_moments(50),
    })
    return handler, summary_path


async def test_summary_result_sends_a_moments_path_not_the_inline_list(orch):
    handler, summary_path = orch
    producer = FakeProducer()
    message = {"payload": {"results": {"parameters": {"summary_result_path": str(summary_path)}}}}

    await handler.handle_summary_result(message, producer, {}, "corr-1")

    [(topic, request)] = producer.sent
    params = request["payload"]["parameters"]
    assert "moments" not in params
    assert topic == "video-contextualize-requests"
    with open(params["moments_path"], encoding="utf-8") as f:  # noqa: ASYNC230 -- test reads a small tmp file, no event loop contention
        on_disk = json.load(f)
    assert len(on_disk) == 50


async def test_contextualize_result_sends_paths_not_inline_lists(orch, tmp_path):
    handler, _ = orch
    state = handler.redis_manager.get_state("corr-1")
    producer = FakeProducer()
    result_moments_path = str(tmp_path / "enriched.json")
    with open(result_moments_path, "w", encoding="utf-8") as f:  # noqa: ASYNC230 -- test writes a small tmp file, no event loop contention
        json.dump(_big_moments(30), f)
    message = {"payload": {"results": {"parameters": {"moments_path": result_moments_path}}}}

    await handler.handle_contextualize_result(message, producer, state, "corr-1")

    [(topic, request)] = producer.sent
    params = request["payload"]["parameters"]
    assert topic == "video-indexer-requests"
    assert "chunking_moments" not in params
    assert "contextualized_moments" not in params
    assert params["contextualized_moments_path"] == result_moments_path
    with open(params["chunking_moments_path"], encoding="utf-8") as f:  # noqa: ASYNC230 -- test reads a small tmp file, no event loop contention
        on_disk = json.load(f)
    assert len(on_disk) == 50


async def test_contextualize_result_tolerates_a_missing_moments_path(orch):
    """No moments_path in the contextualize response (e.g. an old/empty result) --
    must not crash, just forward None instead of a list."""
    handler, _ = orch
    state = handler.redis_manager.get_state("corr-1")
    producer = FakeProducer()
    message = {"payload": {"results": {"parameters": {}}}}

    await handler.handle_contextualize_result(message, producer, state, "corr-1")

    [(_, request)] = producer.sent
    assert request["payload"]["parameters"]["contextualized_moments_path"] is None


# ── video_contextualize_service: reads the request file, writes its own ─────


@pytest.fixture
def contextualize_kh(monkeypatch, tmp_path):
    names = ("config", "kafka_handler", "contextualize", "message_utils")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    monkeypatch.syspath_prepend(_CONTEXTUALIZE_DIR)
    import kafka_handler as kh
    monkeypatch.setattr(kh, "TEMP_FILE_DIR", str(tmp_path / "contextualize_results"))
    yield kh
    for n in names:
        sys.modules.pop(n, None)
    sys.modules.update(saved)


async def test_contextualize_reads_the_request_file_and_leaves_it_for_the_cleanup_cron(contextualize_kh, monkeypatch, tmp_path):
    """Doesn't delete the request-side file itself -- this consumer's auto-commit
    isn't tied to processing success, so a redelivery after a crash needs it
    still there; the video-cleanup cron sweeps it after 24h either way."""
    kh = contextualize_kh

    async def fake_prefixes(summary, moments):
        return [{**m, "contextual_prefix": "p"} for m in moments], []
    monkeypatch.setattr(kh, "generate_contextual_prefixes", fake_prefixes)

    moments_path = tmp_path / "in_moments.json"
    moments_path.write_text(json.dumps(_big_moments(20)))
    message = {"payload": {"request_id": "req-1", "parameters": {
        "video_id": "v1", "global_summary": "g", "moments_path": str(moments_path),
    }}}

    result = await kh.VideoContextualizeKafkaHandler()._handle_contextualize(message)

    assert "moments" not in result["parameters"]
    assert os.path.exists(moments_path), "left for the cleanup cron, not deleted here"
    with open(result["parameters"]["moments_path"], encoding="utf-8") as f:  # noqa: ASYNC230 -- test reads a small tmp file, no event loop contention
        on_disk = json.load(f)
    assert len(on_disk) == 20
    assert on_disk[0]["contextual_prefix"] == "p"


async def test_contextualize_result_includes_a_flagged_batch(contextualize_kh, monkeypatch):
    """CM-4 parity: a guardrail-blocked batch is flagged, not just silently
    given empty contextual_prefix."""
    kh = contextualize_kh

    async def fake_prefixes(summary, moments):
        return ([{**m, "contextual_prefix": ""} for m in moments],
                [{"moment_index": 3, "categories": ["S9"]}])
    monkeypatch.setattr(kh, "generate_contextual_prefixes", fake_prefixes)

    message = {"payload": {"request_id": "req-3", "parameters": {"video_id": "v1", "global_summary": "g"}}}
    result = await kh.VideoContextualizeKafkaHandler()._handle_contextualize(message)

    assert result["parameters"]["moderation_flagged_moment_texts"] == [{"moment_index": 3, "categories": ["S9"]}]


class _FakeHttpxResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("boom", request=None, response=self)


class _FakeHttpxClient:
    def __init__(self, response):
        self._response = response

    async def post(self, *_a, **_kw):
        return self._response


async def test_process_batch_blocked_input_flags_every_moment_in_the_batch(contextualize_kh):
    """_call_inference's 400 PolicyViolationError -- can't tell which moment in
    the batch triggered it, so every moment in the batch is flagged the same
    way, rather than silently losing its contextual_prefix with no record."""
    import asyncio

    import contextualize as ctx

    response = _FakeHttpxResponse(400, {"detail": {"error_type": "PolicyViolationError", "category": "S9,S1", "direction": "input"}})
    client = _FakeHttpxClient(response)
    batch = [{"moment_index": 3, "asr_text": "x"}, {"moment_index": 4, "asr_text": "y"}]

    prefixes, flagged = await ctx._process_batch(asyncio.Semaphore(1), client, "summary", batch)

    assert prefixes == ["", ""]
    assert flagged == [
        {"moment_index": 3, "categories": ["S9", "S1"]},
        {"moment_index": 4, "categories": ["S9", "S1"]},
    ]


async def test_process_batch_transient_failure_flags_nothing(contextualize_kh):
    import asyncio

    import contextualize as ctx

    response = _FakeHttpxResponse(500, {"detail": "boom"})
    client = _FakeHttpxClient(response)
    batch = [{"moment_index": 0, "asr_text": "x"}]

    prefixes, flagged = await ctx._process_batch(asyncio.Semaphore(1), client, "summary", batch)

    assert prefixes == [""] and flagged == []


async def test_contextualize_tolerates_a_missing_moments_path(contextualize_kh, monkeypatch):
    kh = contextualize_kh

    async def fake_prefixes(summary, moments):
        assert moments == []
        return [], []
    monkeypatch.setattr(kh, "generate_contextual_prefixes", fake_prefixes)

    message = {"payload": {"request_id": "req-2", "parameters": {"video_id": "v1", "global_summary": "g"}}}

    result = await kh.VideoContextualizeKafkaHandler()._handle_contextualize(message)

    with open(result["parameters"]["moments_path"], encoding="utf-8") as f:  # noqa: ASYNC230 -- test reads a small tmp file, no event loop contention
        on_disk = json.load(f)
    assert on_disk == []


# ── video_indexer_service: reads both files, cleans both up ─────────────────


@pytest.fixture
def indexer_kh(monkeypatch):
    names = ("config", "kafka_handler", "message_utils", "moderation_fields", "personal_index_publisher")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    monkeypatch.syspath_prepend(_INDEXER_DIR)
    import kafka_handler as kh
    yield kh
    for n in names:
        sys.modules.pop(n, None)
    sys.modules.update(saved)


async def test_indexer_loads_both_moment_files_and_cleans_up_everything(indexer_kh, monkeypatch, tmp_path):
    kh = indexer_kh
    h = kh.VideoIndexerKafkaHandler()

    seen = {}

    async def fake_ingest(summary_result_path, chunking_moments, video_analysis_path, audio_analysis_path,
                           filename, asset_path, version_id, status, contextualized_moments=None, branch_id=""):
        seen["chunking_moments"] = chunking_moments
        seen["contextualized_moments"] = contextualized_moments
        return {"summary_entries": [], "text_entries": []}
    monkeypatch.setattr(h, "ingest_to_search", fake_ingest)

    async def fake_publish(*a, **kw):
        pass
    monkeypatch.setattr(kh, "publish_personal_index", fake_publish)

    sent = []

    class _Producer:
        async def send_and_wait(self, topic, value):
            sent.append((topic, value))
    h.producer = _Producer()

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps([{"payload": {"embedding_type": "summary", "summary": "s"}}]))
    chunking_path = tmp_path / "chunking.json"
    chunking_path.write_text(json.dumps(_big_moments(40)))
    contextualized_path = tmp_path / "contextualized.json"
    contextualized_path.write_text(json.dumps(_big_moments(40)))

    message = {
        "message_id": "m1", "correlation_id": "corr-1",
        "payload": {"user_id": "u1", "parameters": {
            "summary_result_path": str(summary_path),
            "chunking_moments_path": str(chunking_path),
            "contextualized_moments_path": str(contextualized_path),
            "filename": "f.mp4", "asset_path": "video/mp4/f", "version_id": "v1",
        }},
    }

    await h.process_message(message)

    assert len(seen["chunking_moments"]) == 40
    assert len(seen["contextualized_moments"]) == 40
    assert sent and sent[0][1]["payload"]["status"] == "success"
    for p in (summary_path, chunking_path, contextualized_path):
        assert not os.path.exists(p), f"{p} should be cleaned up after indexing"


async def test_indexer_tolerates_missing_moment_paths(indexer_kh, monkeypatch, tmp_path):
    """No chunking_moments_path/contextualized_moments_path at all (e.g. a
    document-type message shape) -- degrades to empty lists, no crash."""
    kh = indexer_kh
    h = kh.VideoIndexerKafkaHandler()

    seen = {}

    async def fake_ingest(summary_result_path, chunking_moments, video_analysis_path, audio_analysis_path,
                           filename, asset_path, version_id, status, contextualized_moments=None, branch_id=""):
        seen["chunking_moments"] = chunking_moments
        seen["contextualized_moments"] = contextualized_moments
        return {"summary_entries": [], "text_entries": []}
    monkeypatch.setattr(h, "ingest_to_search", fake_ingest)

    async def fake_publish(*a, **kw):
        pass
    monkeypatch.setattr(kh, "publish_personal_index", fake_publish)

    class _Producer:
        async def send_and_wait(self, topic, value):
            pass
    h.producer = _Producer()

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps([{"payload": {"embedding_type": "summary", "summary": "s"}}]))

    message = {
        "message_id": "m2", "correlation_id": "corr-2",
        "payload": {"user_id": "u1", "parameters": {
            "summary_result_path": str(summary_path),
            "filename": "f.mp4", "asset_path": "video/mp4/f", "version_id": "v1",
        }},
    }

    await h.process_message(message)

    assert seen["chunking_moments"] == []
    assert seen["contextualized_moments"] == []
