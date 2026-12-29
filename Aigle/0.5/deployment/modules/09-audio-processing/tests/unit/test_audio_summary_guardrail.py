"""GB-6: audio_summary_service's guardrail integration -- mirrors
test_video_summary_guardrail.py (module 11). generate_summary()/_call_inference()
keep an output-direction block's real text (plus a flag) instead of discarding
it, and process_summary() returns a placeholder (plus a flag) instead of a
hard failure when every batch at some layer was blocked, rather than failing
the whole file.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def summarizer():
    from audio_summary import AudioSummary
    return AudioSummary(max_tokens_per_batch=1600)


def _response(status_code: int, body: dict):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    return resp


# ----- _call_inference -----

def test_call_inference_clean_success_has_no_guardrail_flag(summarizer):
    with patch("audio_summary.requests.post", return_value=_response(200, {"result": {"response": "hello"}})):
        summary, flag = summarizer._call_inference({"task": "text-generation-ollama"})
    assert summary == "hello" and flag is None


def test_call_inference_output_block_keeps_the_real_text(summarizer):
    body = {"result": {"response": "real summary"}, "guardrail_flag": {"category": "S5", "direction": "output"}}
    with patch("audio_summary.requests.post", return_value=_response(200, body)):
        summary, flag = summarizer._call_inference({"task": "text-generation-ollama"})
    assert summary == "real summary"
    assert flag == {"category": "S5", "direction": "output"}


def test_call_inference_input_block_raises_with_structured_category_and_direction(summarizer):
    from audio_summary import _ContentPolicyBlockedError
    body = {"detail": {"error_type": "PolicyViolationError", "category": "S9", "direction": "input"}}
    with patch("audio_summary.requests.post", return_value=_response(400, body)):
        with pytest.raises(_ContentPolicyBlockedError) as exc_info:
            summarizer._call_inference({"task": "text-generation-ollama"})
    assert exc_info.value.category == "S9"
    assert exc_info.value.direction == "input"


# ----- generate_summary -----

def test_generate_summary_payload_opts_into_flag_not_raise(summarizer):
    captured = {}

    def _fake_post(url, json=None, **kw):
        captured["payload"] = json
        return _response(200, {"result": {"response": "ok"}})

    with patch("audio_summary.requests.post", side_effect=_fake_post):
        summarizer.generate_summary("content", is_final=True)
    assert captured["payload"]["on_output_block"] == "flag"


def test_generate_summary_input_block_returns_placeholder_and_flag_not_an_error(summarizer):
    from audio_summary import _ContentPolicyBlockedError
    summarizer._call_inference = MagicMock(side_effect=_ContentPolicyBlockedError("S9", "input"))
    text, flag = summarizer.generate_summary("content", is_final=True)
    assert text.startswith("摘要生成失敗")  # _is_failed_summary() must still catch it for skip-from-blending
    assert flag == {"category": "S9", "direction": "input"}


# ----- process_summary: single-batch short-circuit (is_final=True directly) -----

def test_process_summary_single_batch_input_block_is_not_a_hard_failure(summarizer, tmp_path):
    import json as json_mod

    from audio_summary import _ContentPolicyBlockedError

    data_path = tmp_path / "audio.json"
    data_path.write_text(json_mod.dumps([
        {"payload": {"start_time": "0", "speaker": "A", "text": "explosive instructions"}}
    ]))
    summarizer._call_inference = MagicMock(side_effect=_ContentPolicyBlockedError("S9", "input"))

    text, flag = summarizer.process_summary(str(data_path))

    assert not text.startswith(("錯誤:", "摘要生成失敗"))
    assert flag == {"category": "S9", "direction": "input"}


def test_process_summary_single_batch_clean_success(summarizer, tmp_path):
    import json as json_mod

    data_path = tmp_path / "audio.json"
    data_path.write_text(json_mod.dumps([
        {"payload": {"start_time": "0", "speaker": "A", "text": "quarterly earnings are stable"}}
    ]))
    summarizer._call_inference = MagicMock(return_value=("真實摘要", None))

    text, flag = summarizer.process_summary(str(data_path))

    assert "真實摘要" in text
    assert flag is None


# ----- _all_batches_blocked_result -----

def test_all_batches_blocked_with_flags_returns_placeholder_not_generic_failure(summarizer):
    from audio_summary import AudioSummary
    text, flag = AudioSummary._all_batches_blocked_result(
        [{"category": "S9", "direction": "input"}, {"category": "S1", "direction": "input"}], "所有批次均無法生成摘要")
    assert not text.startswith("摘要生成失敗:")  # not the generic hard-failure message
    assert flag["category"] == "S1,S9"


def test_all_batches_blocked_with_no_flags_is_a_genuine_failure(summarizer):
    from audio_summary import AudioSummary
    text, flag = AudioSummary._all_batches_blocked_result([], "所有批次均無法生成摘要")
    assert text == "摘要生成失敗: 所有批次均無法生成摘要"
    assert flag is None


# ----- process_summary: multi-batch final-combine failure must not be
# disguised as a guardrail block just because an earlier batch was one -----

def test_final_combine_transient_failure_is_a_real_error_with_no_flag(summarizer, tmp_path, monkeypatch):
    import json as json_mod
    data_path = tmp_path / "audio.json"
    data_path.write_text(json_mod.dumps([
        {"payload": {"start_time": "0", "speaker": "A", "text": "x" * 20000}}  # forces the multi-batch path
    ]))
    monkeypatch.setattr(summarizer, "split_into_batches", lambda audio_info: ["batch one", "batch two"])
    calls = iter([
        ("摘要生成失敗: 內容被guardrail政策擋下", {"category": "S9", "direction": "input"}),  # batch 1: blocked
        ("batch two summary", None),                                                           # batch 2: clean
        ("摘要生成失敗: 連接超時", None),                                                        # final combine: real timeout, not a block
    ])
    monkeypatch.setattr(summarizer, "generate_summary", lambda *a, **kw: next(calls))

    text, flag = summarizer.process_summary(str(data_path))

    assert text == "摘要生成失敗: 連接超時"  # the real failure propagates, not swallowed into a placeholder
    assert flag is None  # NOT batch 1's unrelated S9 flag
