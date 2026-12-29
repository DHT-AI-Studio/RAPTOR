import concurrent.futures
import importlib
import os
import platform
import sys
import types

import pytest

_RECOGNIZER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "audio_recognizer_service",
)
_SHADOWED = ("config", "kafka_handler")


@pytest.fixture
def load(monkeypatch):
    saved = {n: sys.modules.pop(n) for n in _SHADOWED if n in sys.modules}
    stubs = {
        "aiokafka": {"AIOKafkaConsumer": object, "AIOKafkaProducer": object},
        "audio_recognition": {"AudioRecognitionClient": object},
        "dotenv": {"load_dotenv": lambda *a, **kw: None},
        "message_utils": {"MessageBuilder": object},
        "raptor_tracing": {"consume": lambda *a, **kw: None},
    }
    for name, attrs in stubs.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    sys.path.insert(0, _RECOGNIZER_DIR)

    def _load(machine, name="config"):
        monkeypatch.setattr(platform, "machine", lambda: machine)
        for n in _SHADOWED:
            sys.modules.pop(n, None)
        return importlib.import_module(name)

    try:
        yield _load
    finally:
        sys.path.remove(_RECOGNIZER_DIR)
        for n in _SHADOWED:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def test_shared_pool_fits_a_batch_on_arm64_only(load, monkeypatch):
    monkeypatch.setenv("WHISPER_HF_BATCH_SIZE", "8")
    assert load("aarch64").ASYNC_PROCESSING_CONFIG["shared_pool_workers"] == 8
    assert load("x86_64").ASYNC_PROCESSING_CONFIG["shared_pool_workers"] == 1


@pytest.mark.parametrize(("machine", "expected"), [("aarch64", 8), ("x86_64", 1)])
def test_kafka_handler_runs_as_many_chunks_as_the_shared_pool(load, monkeypatch, machine, expected):
    monkeypatch.setenv("WHISPER_HF_BATCH_SIZE", "8")
    kh = load(machine, "kafka_handler")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=kh.ASYNC_PROCESSING_CONFIG["shared_pool_workers"])
    try:
        handler = kh.AudioRecognizerKafkaHandler(recognition_client=object(), thread_pool=pool)
        assert handler.task_semaphore._value == expected
    finally:
        pool.shutdown()
