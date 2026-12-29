import asyncio
import importlib
import os
import sys
import types

import pytest

_ANALYSIS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "audio_analysis_service",
)
_SHADOWED = ("config", "kafka_handler", "message_utils", "redis_manager", "audio_converter", "result_merger")


@pytest.fixture
def kh(monkeypatch):
    saved = {name: sys.modules.pop(name) for name in _SHADOWED if name in sys.modules}
    monkeypatch.setitem(sys.modules, "ffmpeg", types.ModuleType("ffmpeg"))
    sys.path.insert(0, _ANALYSIS_DIR)
    try:
        yield importlib.import_module("kafka_handler")
    finally:
        sys.path.remove(_ANALYSIS_DIR)
        for name in _SHADOWED:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


class _FakeRedis:
    def __init__(self):
        self.states = {}

    def set_state(self, cid, state):
        self.states[cid] = dict(state)
        return True

    def get_state(self, cid):
        return dict(self.states[cid]) if cid in self.states else None

    def update_state(self, cid, updates):
        self.states[cid].update(updates)
        return True


class _FakeProducer:
    def __init__(self):
        self.sent = []

    async def send(self, topic, msg):
        self.sent.append((topic, msg))


def _handler(kh):
    h = kh.AudioAnalysisKafkaHandler.__new__(kh.AudioAnalysisKafkaHandler)
    h.redis_manager = _FakeRedis()
    h.completions = 0

    async def _done(producer, state, cid):
        h.completions += 1

    h.check_analysis_completion = _done
    return h


def _original():
    return {
        "correlation_id": "cid-1",
        "source_service": "video_orchestrator_service",
        "payload": {"request_id": "req-1", "user_id": "u1", "parameters": {"primary_filename": "a.mp4"}},
    }


def _recognizer_sends(kh, producer):
    return [m for t, m in producer.sent if t == kh.KAFKA_TOPIC_RECOGNIZER_REQUEST]


def test_only_window_of_chunks_sent_up_front(kh):
    h, producer = _handler(kh), _FakeProducer()
    chunks = [{"start_offset": float(i * 10), "path": f"/tmp/c{i}.wav"} for i in range(10)]
    h.redis_manager.set_state("cid-1", {"original_message": _original(), "recognizer_chunks_total": 10, "recognizer_chunk_results": []})

    asyncio.run(h.send_parallel_analysis_requests(_original(), producer, "/tmp/a.wav", {}, chunks))

    sent = _recognizer_sends(kh, producer)
    assert len(sent) == kh.ASR_CHUNK_WINDOW
    state = h.redis_manager.get_state("cid-1")
    assert len(state["recognizer_chunk_pending"]) == 10 - kh.ASR_CHUNK_WINDOW
    assert set(state["recognizer_chunk_request_map"]) == {m["payload"]["request_id"] for m in sent}


def test_each_result_releases_next_chunk_until_all_merged(kh, monkeypatch):
    h, producer = _handler(kh), _FakeProducer()
    monkeypatch.setattr(h, "_merge_recognizer_chunks", lambda results, cid: "/tmp/merged.json", raising=False)
    chunks = [{"start_offset": float(i * 10), "path": f"/tmp/c{i}.wav"} for i in range(10)]
    h.redis_manager.set_state("cid-1", {"original_message": _original(), "recognizer_chunks_total": 10, "recognizer_chunk_results": []})
    asyncio.run(h.send_parallel_analysis_requests(_original(), producer, "/tmp/a.wav", {}, chunks))

    answered = 0
    while answered < 10:
        req = _recognizer_sends(kh, producer)[answered]
        result = {"correlation_id": "cid-1", "message_type": "RESPONSE",
                  "payload": {"request_id": req["payload"]["request_id"], "status": "success", "result_path": f"/r{answered}"}}
        asyncio.run(h.handle_recognizer_result(result, producer))
        answered += 1
        in_flight = len(_recognizer_sends(kh, producer)) - answered
        assert in_flight == min(kh.ASR_CHUNK_WINDOW, 10 - answered)

    sent = _recognizer_sends(kh, producer)
    assert [m["payload"]["parameters"]["temp_file_path"] for m in sent] == [c["path"] for c in chunks]
    offsets = sorted(r["start_offset"] for r in h.redis_manager.get_state("cid-1")["recognizer_chunk_results"])
    assert offsets == [c["start_offset"] for c in chunks]
    assert h.completions == 1
