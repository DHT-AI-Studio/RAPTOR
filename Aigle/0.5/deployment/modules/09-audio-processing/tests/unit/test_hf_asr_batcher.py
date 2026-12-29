import importlib
import os
import sys
import threading
import types

import pytest

_RECOGNIZER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "audio_recognizer_service",
)
_SHADOWED = ("config", "processors", "processors.recognizer")


class _OOM(Exception):
    pass


@pytest.fixture
def mod(monkeypatch):
    saved = {name: sys.modules.pop(name) for name in _SHADOWED if name in sys.modules}
    stubs = {
        "torch": {"cuda": types.SimpleNamespace(is_available=lambda: False, OutOfMemoryError=_OOM, empty_cache=lambda: None),
                  "float16": "float16", "float32": "float32", "no_grad": lambda: None},
        "transformers": {"pipeline": lambda *a, **kw: None},
        "langsmith": {"traceable": lambda *a, **kw: (lambda f: f)},
        "dotenv": {"load_dotenv": lambda *a, **kw: None},
        "ffmpeg": {},
        "whisperx": {},
    }
    for name, attrs in stubs.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    sys.path.insert(0, _RECOGNIZER_DIR)
    try:
        yield importlib.import_module("processors.recognizer")
    finally:
        sys.path.remove(_RECOGNIZER_DIR)
        for name in _SHADOWED:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


class _Pipe:
    def __init__(self, oom_over=None):
        self.calls, self.oom_over = [], oom_over

    def __call__(self, audio, batch_size=None, **kw):
        if isinstance(audio, list):
            self.calls.append(len(audio))
            if self.oom_over and len(audio) > self.oom_over:
                raise _OOM()
            return [{"text": a} for a in audio]
        self.calls.append(1)
        if audio == "bad":
            raise ValueError("decode failed")
        return {"text": audio}


def _submit_all(batcher, audios):
    out, errs = {}, {}

    def go(a):
        try:
            out[a] = batcher(a)
        except Exception as e:  # noqa: BLE001
            errs[a] = e

    ts = [threading.Thread(target=go, args=(a,)) for a in audios]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    return out, errs


def test_concurrent_chunks_share_one_batch_and_get_their_own_text(mod):
    pipe = _Pipe()
    b = mod._HFBatcher(pipe, 8, 0.5, threading.Semaphore(1), {})
    out, errs = _submit_all(b, [f"a{i}" for i in range(4)])
    assert not errs
    assert {k: v["text"] for k, v in out.items()} == {f"a{i}": f"a{i}" for i in range(4)}
    assert sum(pipe.calls) == 4 and max(pipe.calls) > 1


def test_batch_never_exceeds_size(mod):
    pipe = _Pipe()
    b = mod._HFBatcher(pipe, 3, 0.5, threading.Semaphore(1), {})
    _submit_all(b, [f"a{i}" for i in range(7)])
    assert max(pipe.calls) <= 3 and sum(pipe.calls) == 7


def test_oom_batch_falls_back_to_one_by_one(mod):
    pipe = _Pipe(oom_over=1)
    b = mod._HFBatcher(pipe, 8, 0.5, threading.Semaphore(1), {})
    out, errs = _submit_all(b, ["a", "b", "c"])
    assert not errs and sorted(out) == ["a", "b", "c"]


def test_a_failure_reaches_the_caller_and_the_batcher_keeps_running(mod):
    pipe = _Pipe()
    b = mod._HFBatcher(pipe, 1, 0.0, threading.Semaphore(1), {})
    with pytest.raises(ValueError):
        b("bad")
    assert b("ok") == {"text": "ok"}
