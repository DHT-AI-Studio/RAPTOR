"""The policy engine's signal call sends the same num_ctx and keep_alive as every other guard-model call."""
import asyncio
import json
from types import SimpleNamespace

import httpx
from app.engine import signal


def test_signal_call_sends_guard_num_ctx_and_keep_alive(monkeypatch):
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"category": "general", "confidence": "low"}'}})

    monkeypatch.setattr(signal, "get_settings", lambda: SimpleNamespace(guard_num_ctx=4096, ollama_keep_alive=-1))
    monkeypatch.setattr(signal, "get_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    result = asyncio.run(signal.extract_signal("hello", "llama-guard3:8b", "http://ollama", 5.0))

    assert result.category == "general"
    assert sent["options"] == {"temperature": 0.0, "num_ctx": 4096}
    assert sent["keep_alive"] == -1
