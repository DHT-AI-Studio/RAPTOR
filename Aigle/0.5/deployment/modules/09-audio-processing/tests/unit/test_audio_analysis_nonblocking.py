import asyncio
import importlib
import os
import sys
import time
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


class _SlowConverter:
    def extract_audio_if_video(self, path):
        time.sleep(0.2)
        return path

    def get_audio_info(self, path):
        time.sleep(0.2)
        return {"duration": 30.0, "sample_rate": 16000}

    def extract_audio_segment(self, path, start, end, out):
        time.sleep(0.1)
        return out


class _Redis:
    def set_state(self, cid, state):
        return True


def test_ffmpeg_work_does_not_block_event_loop(kh, tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    h = kh.AudioAnalysisKafkaHandler.__new__(kh.AudioAnalysisKafkaHandler)
    h.audio_converter = _SlowConverter()
    h.redis_manager = _Redis()
    sent = {}

    async def _send(message, producer, audio_path, info, chunks):
        sent["chunks"] = chunks

    h.send_parallel_analysis_requests = _send
    moments = [{"start_time": i * 20, "end_time": i * 20 + 20} for i in range(3)]
    msg = {
        "correlation_id": "cid-1",
        "payload": {"request_id": "r1", "parameters": {
            "file_path": str(src), "primary_filename": "a.mp4", "moments": moments}},
    }

    async def run():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        t = asyncio.create_task(ticker())
        await h.handle_audio_analysis_request(msg, producer=None)
        t.cancel()
        return ticks

    ticks = asyncio.run(run())
    assert len(sent["chunks"]) == 3
    assert ticks >= 20


def test_consumer_has_long_session_timeout(kh):
    cfg = kh.KAFKA_CONSUMER_CONFIG
    assert cfg["session_timeout_ms"] >= 60000
    assert cfg["max_poll_interval_ms"] >= 300000

