import importlib
import os
import sys
import types
from collections import OrderedDict

import pytest

_RECOGNIZER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "audio_recognizer_service",
)
_SHADOWED = ("config", "processors", "processors.recognizer")
_STUBS = {
    "torch": {"cuda": types.SimpleNamespace(is_available=lambda: False, OutOfMemoryError=MemoryError, empty_cache=lambda: None),
              "float16": "float16", "float32": "float32", "no_grad": lambda: None},
    "transformers": {"pipeline": lambda *a, **kw: None},
    "langsmith": {"traceable": lambda *a, **kw: (lambda f: f)},
    "dotenv": {"load_dotenv": lambda *a, **kw: None},
    "ffmpeg": {},
}


@pytest.fixture
def rec(monkeypatch):
    saved = {name: sys.modules.pop(name) for name in _SHADOWED if name in sys.modules}
    wx = types.ModuleType("whisperx")
    wx.calls = []

    def load_align_model(language_code, device):
        wx.calls.append(("load", language_code))
        return f"align-{language_code}", {"language": language_code}

    def align(segments, model, metadata, audio, device, return_char_alignments=False):
        wx.calls.append(("align", model, [s["text"] for s in segments]))
        return {"segments": [{**s, "words": [{"word": s["text"], "start": s["start"], "end": s["end"], "score": 0.9}]}
                             for s in segments]}

    wx.load_align_model, wx.align = load_align_model, align
    monkeypatch.setitem(sys.modules, "whisperx", wx)
    for name, attrs in _STUBS.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    sys.path.insert(0, _RECOGNIZER_DIR)
    try:
        mod = importlib.import_module("processors.recognizer")
        yield mod, wx
    finally:
        sys.path.remove(_RECOGNIZER_DIR)
        for name in _SHADOWED:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


class _FakePipeline:
    def __init__(self, chunks):
        self.chunks, self.kwargs = chunks, None

    def __call__(self, audio, **kwargs):
        self.kwargs = kwargs
        return {"text": " ".join(c["text"] for c in self.chunks), "chunks": self.chunks}


def _recognizer(mod, chunks, language="en"):
    import threading

    r = object.__new__(mod.SpeechRecognizer)
    r.device, r.model = "cpu", _FakePipeline(chunks)
    r._inference_sem, r._align_models = threading.Semaphore(1), OrderedDict()
    r._detect_language_hf = lambda audio: language
    return r


def test_none_timestamps_carry_the_previous_end_and_empty_chunks_are_dropped(rec):
    mod, _ = rec
    segs = mod._hf_chunks_to_segments([
        {"text": " a ", "timestamp": (0.0, 2.0)},
        {"text": "  ", "timestamp": (2.0, 3.0)},
        {"text": "b", "timestamp": (None, None)},
        {"text": "c", "timestamp": (4.0, None)},
    ])
    assert segs == [{"start": 0.0, "end": 2.0, "text": "a"}, {"start": 2.0, "end": 2.0, "text": "b"},
                    {"start": 4.0, "end": 4.0, "text": "c"}]


def test_segment_timestamps_are_requested_and_words_come_from_alignment(rec):
    mod, wx = rec
    r = _recognizer(mod, [{"text": "hello there.", "timestamp": (0.0, 1.5)}, {"text": "bye", "timestamp": (1.5, 2.0)}])
    out = r._transcribe_hf(object())
    assert r.model.kwargs["return_timestamps"] is True
    assert out["language"] == "en"
    assert [s["text"] for s in out["segments"]] == ["hello there.", "bye"]
    assert out["segments"][0]["words"][0]["start"] == 0.0
    assert ("load", "en") in wx.calls


def test_align_model_is_reused_for_the_same_language(rec):
    mod, wx = rec
    r = _recognizer(mod, [{"text": "x", "timestamp": (0.0, 1.0)}], language="zh")
    r._transcribe_hf(object())
    r._transcribe_hf(object())
    assert [c for c in wx.calls if c[0] == "load"] == [("load", "zh")]


def test_alignment_failure_keeps_segments_without_words(rec, monkeypatch):
    mod, wx = rec

    def boom(*a, **kw):
        raise ValueError("no align model for language")

    monkeypatch.setattr(wx, "align", boom)
    r = _recognizer(mod, [{"text": "x", "timestamp": (0.0, 1.0)}], language="zh")
    out = r._transcribe_hf(object())
    assert out == {"segments": [{"start": 0.0, "end": 1.0, "text": "x"}], "language": "zh"}


def test_failed_language_detection_falls_back_to_zh(rec):
    mod, wx = rec
    r = _recognizer(mod, [{"text": "x", "timestamp": (0.0, 1.0)}], language=None)
    assert r._transcribe_hf(object())["language"] == "zh"
    assert ("load", "zh") in wx.calls


def test_no_speech_skips_alignment(rec):
    mod, wx = rec
    r = _recognizer(mod, [])
    assert r._transcribe_hf(object()) == {"segments": [], "language": "en"}
    assert wx.calls == []


def test_switching_languages_back_and_forth_loads_each_align_model_once(rec):
    mod, wx = rec
    r = _recognizer(mod, [{"text": "x", "timestamp": (0.0, 1.0)}])
    for lang in ("zh", "en", "zh", "en"):
        r._detect_language_hf = lambda audio, lang=lang: lang
        r._transcribe_hf(object())
    assert [c for c in wx.calls if c[0] == "load"] == [("load", "zh"), ("load", "en")]
    assert [c[1] for c in wx.calls if c[0] == "align"] == ["align-zh", "align-en", "align-zh", "align-en"]


class _FakeWhisperX:
    def __init__(self, languages):
        self.languages = iter(languages)

    def transcribe(self, audio, batch_size):
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "x"}], "language": next(self.languages)}


def _whisperx_recognizer(mod, languages):
    import threading

    r = object.__new__(mod.SpeechRecognizer)
    r.device, r.batch_size, r.model = "cpu", 16, _FakeWhisperX(languages)
    r._inference_sem, r._align_models = threading.Semaphore(1), OrderedDict()
    return r


def test_amd64_path_loads_each_language_align_model_once(rec):
    mod, wx = rec
    r = _whisperx_recognizer(mod, ["zh", "zh", "en", "zh", "en"])
    for _ in range(5):
        out = r._transcribe_whisperx("audio")
        assert out["segments"][0]["words"]
    assert [c for c in wx.calls if c[0] == "load"] == [("load", "zh"), ("load", "en")]
    assert out["language"] == "en"


def test_align_cache_evicts_least_recently_used_language_past_the_cap(rec):
    mod, wx = rec
    r = _whisperx_recognizer(mod, [])
    for lang in ("zh", "en", "fr", "zh", "ja", "en"):
        r._get_align_model(lang)
    assert list(r._align_models) == ["zh", "ja", "en"]
    assert [c[1] for c in wx.calls if c[0] == "load"] == ["zh", "en", "fr", "ja", "en"]


def test_amd64_align_failure_keeps_unaligned_segments_and_language(rec):
    mod, wx = rec
    r = _whisperx_recognizer(mod, ["zh"])

    def broken(*a, **kw):
        raise RuntimeError("no align model for this language")

    wx.align = broken
    out = r._transcribe_whisperx("audio")
    assert out == {"segments": [{"start": 0.0, "end": 1.0, "text": "x"}], "language": "zh"}
