"""_llm_answer's length cap comes from LLM_ANSWER_MAX_TOKENS, and a reply cut off at it is logged.

Run from the 21-agent-protocol/ directory:
    python -m pytest tests/unit/test_answer_max_tokens.py -v
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "agents"))

import pipeline


class _Resp:
    def __init__(self, finish_reason):
        self._finish = finish_reason

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": " answer "}, "finish_reason": self._finish}]}


def _call(monkeypatch, finish_reason, env=None):
    sent = {}

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json):
            sent.update(json)
            return _Resp(finish_reason)

    monkeypatch.setattr(pipeline.httpx, "AsyncClient", _Client)
    monkeypatch.delenv("LLM_ANSWER_MAX_TOKENS", raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    warnings = []
    monkeypatch.setattr(pipeline.logger, "warning", lambda msg, *a: warnings.append(msg.format(*a)))
    answer = asyncio.run(pipeline._llm_answer("prompt"))
    return answer, sent, warnings


def test_default_cap_is_1024(monkeypatch):
    answer, sent, warnings = _call(monkeypatch, "stop")
    assert sent["max_tokens"] == 1024
    assert answer == "answer"
    assert warnings == []


def test_cap_from_env(monkeypatch):
    _, sent, _ = _call(monkeypatch, "stop", {"LLM_ANSWER_MAX_TOKENS": "2048"})
    assert sent["max_tokens"] == 2048


def test_cut_off_answer_is_logged(monkeypatch):
    answer, _, warnings = _call(monkeypatch, "length", {"LLM_ANSWER_MAX_TOKENS": "512"})
    assert answer == "answer"
    assert warnings == ["[Pipeline] LLM answer hit max_tokens=512 and was cut off"]
