"""GB-6: video_summary_service's guardrail integration.

generate_summary()/_call_inference() keep an output-direction guardrail block's
real generated text (plus a flag) instead of discarding it, and return a
placeholder (plus a flag) for an input-direction block instead of failing the
whole video -- see video_orchestrator_service's handle_summary_result and
test_moment_flag_reporting.py's _report_summary_flag tests for the rest of
this chain.

Run from the 11-video-processing/ directory: pytest tests/unit/ -v
"""
from __future__ import annotations

import importlib.util
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

_SERVICE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "video_summary_service",
)


def _load(name: str, path: str):
    """Import one service file under its own name, without putting its service
    directory on sys.path -- video_summary_service/config.py and
    video_orchestrator_service/config.py (also imported, via conftest.py's
    autouse patched_redis fixture) share a bare module name and would shadow
    each other otherwise. Same pattern as test_video_moderation.py's loader."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def video_summary(monkeypatch):
    module = _load("video_summary_gb6", os.path.join(_SERVICE_DIR, "video_summary.py"))
    # Avoid a real (network/cache-dependent) tokenizer load -- calculate_tokens()
    # is not part of what this test file covers.
    monkeypatch.setattr(
        module.AutoTokenizer, "from_pretrained",
        staticmethod(lambda *a, **kw: SimpleNamespace(encode=lambda text: list(text))),
    )
    return module


@pytest.fixture
def summarizer(video_summary):
    return video_summary.VideoSummary()


def _response(status_code: int, body: dict):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    return resp


# ----- _call_inference: the HTTP boundary -----

def test_call_inference_clean_success_has_no_guardrail_flag(video_summary, summarizer):
    with patch.object(video_summary.requests, "post", return_value=_response(200, {"result": {"response": "hello"}})):
        summary, flag = summarizer._call_inference({"task": "text-generation-ollama"})
    assert summary == "hello"
    assert flag is None


def test_call_inference_output_block_keeps_the_real_text(video_summary, summarizer):
    body = {"result": {"response": "real summary"},
            "guardrail_flag": {"category": "S5", "direction": "output"}}
    with patch.object(video_summary.requests, "post", return_value=_response(200, body)):
        summary, flag = summarizer._call_inference({"task": "text-generation-ollama"})
    assert summary == "real summary"
    assert flag == {"category": "S5", "direction": "output"}


def test_call_inference_input_block_raises_with_structured_category_and_direction(video_summary, summarizer):
    body = {"detail": {"error_type": "PolicyViolationError", "category": "S1", "direction": "input"}}
    with patch.object(video_summary.requests, "post", return_value=_response(400, body)):
        with pytest.raises(video_summary._ContentPolicyBlockedError) as exc_info:
            summarizer._call_inference({"task": "text-generation-ollama"})
    assert exc_info.value.category == "S1"
    assert exc_info.value.direction == "input"


# ----- generate_summary: payload shape + exception-boundary handling -----

def test_generate_summary_payload_opts_into_flag_not_raise(video_summary, summarizer):
    captured = {}

    def _fake_post(url, json=None, **kw):
        captured["payload"] = json
        return _response(200, {"result": {"response": "ok"}})

    with patch.object(video_summary.requests, "post", side_effect=_fake_post):
        summarizer.generate_summary("prompt")
    assert captured["payload"]["on_output_block"] == "flag"


def test_generate_summary_output_block_passes_real_text_and_flag_through(summarizer):
    summarizer._call_inference = MagicMock(return_value=("real summary", {"category": "S5", "direction": "output"}))
    text, flag = summarizer.generate_summary("prompt")
    assert "real summary" in text
    assert flag == {"category": "S5", "direction": "output"}


def test_generate_summary_input_block_returns_placeholder_and_flag_not_an_error(video_summary, summarizer):
    summarizer._call_inference = MagicMock(side_effect=video_summary._ContentPolicyBlockedError("S1", "input"))
    text, flag = summarizer.generate_summary("prompt")
    assert not text.startswith(("錯誤:", "摘要生成失敗"))  # kafka_handler.py's fast-fail check must not catch this
    assert "S1" in text
    assert flag == {"category": "S1", "direction": "input"}


def test_generate_summary_transient_failure_is_a_real_error_with_no_flag(video_summary, summarizer):
    summarizer._call_inference = MagicMock(side_effect=video_summary._TransientInferenceError("摘要生成失敗: HTTP 500"))
    text, flag = summarizer.generate_summary("prompt")
    assert text.startswith("摘要生成失敗")
    assert flag is None
