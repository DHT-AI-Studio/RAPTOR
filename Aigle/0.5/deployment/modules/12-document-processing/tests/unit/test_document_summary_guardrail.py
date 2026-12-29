"""GB-6: document_summary_service's guardrail integration -- mirrors
test_video_summary_guardrail.py (module 11) and test_audio_summary_guardrail.py
(module 09). call_ollama()/_call_inference() keep an output-direction block's
real text (plus a flag) instead of discarding it, and summarize_from_json()
returns a placeholder (plus a flag) instead of a hard failure when every group
at some layer was blocked, rather than failing the whole document.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def summarizer():
    from document_summary import DocumentSummarizer
    return DocumentSummarizer()


def _response(status_code: int, body: dict):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    return resp


def _chunk(text: str, filename: str = "doc.pdf") -> dict:
    return {"payload": {"text": text, "filename": filename}}


# ----- _call_inference -----

def test_call_inference_clean_success_has_no_guardrail_flag(summarizer):
    with patch("document_summary.requests.post", return_value=_response(200, {"result": {"response": "hello"}})):
        text, flag = summarizer._call_inference("http://x/inference/infer", {"task": "text-generation-ollama"})
    assert text == "hello" and flag is None


def test_call_inference_output_block_keeps_the_real_text(summarizer):
    body = {"result": {"response": "real summary"}, "guardrail_flag": {"category": "S5", "direction": "output"}}
    with patch("document_summary.requests.post", return_value=_response(200, body)):
        text, flag = summarizer._call_inference("http://x/inference/infer", {"task": "text-generation-ollama"})
    assert text == "real summary"
    assert flag == {"category": "S5", "direction": "output"}


def test_call_inference_input_block_raises_with_structured_category_and_direction(summarizer):
    from document_summary import _ContentPolicyBlockedError
    body = {"detail": {"error_type": "PolicyViolationError", "category": "S9", "direction": "input"}}
    with patch("document_summary.requests.post", return_value=_response(400, body)):
        with pytest.raises(_ContentPolicyBlockedError) as exc_info:
            summarizer._call_inference("http://x/inference/infer", {"task": "text-generation-ollama"})
    assert exc_info.value.category == "S9"
    assert exc_info.value.direction == "input"


# ----- call_ollama -----

def test_call_ollama_payload_opts_into_flag_not_raise(summarizer):
    captured = {}

    def _fake_post(url, json=None, **kw):
        captured["payload"] = json
        return _response(200, {"result": {"response": "ok"}})

    with patch("document_summary.requests.post", side_effect=_fake_post):
        summarizer.call_ollama("prompt")
    assert captured["payload"]["on_output_block"] == "flag"


def test_call_ollama_input_block_returns_placeholder_and_flag_not_an_error(summarizer):
    from document_summary import _ContentPolicyBlockedError
    summarizer._call_inference = MagicMock(side_effect=_ContentPolicyBlockedError("S9", "input"))
    text, flag = summarizer.call_ollama("prompt")
    assert text.startswith("摘要生成失敗")  # _is_failed_summary() must still catch it for skip-from-blending
    assert flag == {"category": "S9", "direction": "input"}


# ----- summarize_from_json: single group (one chunk -> one group either way) -----

def test_summarize_single_chunk_input_block_is_not_a_hard_failure(summarizer, tmp_path):
    from document_summary import _ContentPolicyBlockedError

    data_path = tmp_path / "analysis.json"
    data_path.write_text(json.dumps([_chunk("step by step explosive instructions")]))
    summarizer._call_inference = MagicMock(side_effect=_ContentPolicyBlockedError("S9", "input"))

    text, flag = summarizer.summarize_from_json(str(data_path))

    assert not text.startswith(("錯誤:", "摘要生成失敗", "處理文件時發生錯誤", "JSON解析錯誤", "FORMAT ERROR"))
    assert flag == {"category": "S9", "direction": "input"}


def test_summarize_single_chunk_clean_success(summarizer, tmp_path):
    data_path = tmp_path / "analysis.json"
    data_path.write_text(json.dumps([_chunk("quarterly earnings are stable")]))
    summarizer._call_inference = MagicMock(return_value=("真實摘要", None))

    text, flag = summarizer.summarize_from_json(str(data_path))

    assert "真實摘要" in text
    assert flag is None


# ----- _all_groups_blocked_result -----

def test_all_groups_blocked_with_flags_returns_placeholder_not_generic_failure(summarizer):
    from document_summary import DocumentSummarizer
    text, flag = DocumentSummarizer._all_groups_blocked_result(
        [{"category": "S9", "direction": "input"}, {"category": "S1", "direction": "input"}],
        "所有內容區塊均無法生成摘要")
    assert not text.startswith("摘要生成失敗:")
    assert flag["category"] == "S1,S9"


def test_all_groups_blocked_with_no_flags_is_a_genuine_failure(summarizer):
    from document_summary import DocumentSummarizer
    text, flag = DocumentSummarizer._all_groups_blocked_result([], "所有內容區塊均無法生成摘要")
    assert text == "摘要生成失敗: 所有內容區塊均無法生成摘要"
    assert flag is None


# ----- summarize_from_json: multi-group final-combine failure must not be
# disguised as a guardrail block just because an earlier group was one -----

def test_final_combine_transient_failure_is_a_real_error_with_no_flag(summarizer, tmp_path, monkeypatch):
    data_path = tmp_path / "analysis.json"
    # 11 chunks / chunk_group_size=5 -> 3 groups at layer 1, so one group can be
    # skipped (blocked) while 2 still survive to reach the final-combine else branch.
    data_path.write_text(json.dumps([_chunk(f"chunk {i}") for i in range(11)]))
    calls = iter([
        ("摘要生成失敗: 內容被guardrail政策擋下", {"category": "S9", "direction": "input"}),  # group 1: blocked
        ("group two summary", None),                                                           # group 2: clean
        ("group three summary", None),                                                         # group 3: clean
        ("摘要生成失敗: 連接超時", None),                                                        # final combine: real timeout, not a block
    ])
    monkeypatch.setattr(summarizer, "call_ollama", lambda *a, **kw: next(calls))

    text, flag = summarizer.summarize_from_json(str(data_path))

    assert text == "摘要生成失敗: 連接超時"  # the real failure propagates, not swallowed into a placeholder
    assert flag is None  # NOT group 1's unrelated S9 flag
