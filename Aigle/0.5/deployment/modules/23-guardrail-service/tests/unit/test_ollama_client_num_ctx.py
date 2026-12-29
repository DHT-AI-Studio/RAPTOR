"""Every guard-model call sends GUARD_NUM_CTX, and a prompt that fills it is logged as truncated."""
import asyncio
import logging
from types import SimpleNamespace

import pytest
from app.adapters import ollama_client
from app.adapters.base import GuardRequest


@pytest.fixture
def sent(monkeypatch):
    captured = {"reply": {"message": {"content": "safe"}, "prompt_eval_count": 200}}
    monkeypatch.setattr(ollama_client, "get_settings",
                        lambda: SimpleNamespace(ollama_keep_alive=-1, guard_num_ctx=4096))

    async def fake_post(path, payload, model, label):
        captured["path"], captured["payload"] = path, payload
        return captured["reply"]

    monkeypatch.setattr(ollama_client, "_post", fake_post)
    return captured


def test_guard_num_ctx_is_added_to_the_adapters_options(sent):
    request = GuardRequest(endpoint="chat", payload={"messages": [], "options": {"temperature": 0.0}})
    asyncio.run(ollama_client.call("llama-guard3:8b", request))
    assert sent["payload"]["options"] == {"num_ctx": 4096, "temperature": 0.0}
    assert sent["payload"]["keep_alive"] == -1


def test_generate_calls_get_it_too(sent):
    sent["reply"] = {"response": "safe"}
    asyncio.run(ollama_client.call("llama-guard3:8b", GuardRequest(endpoint="generate", payload={"prompt": "x"})))
    assert sent["path"] == "/api/generate"
    assert sent["payload"]["options"] == {"num_ctx": 4096}


def test_an_adapters_own_num_ctx_wins(sent):
    request = GuardRequest(endpoint="chat", payload={"messages": [], "options": {"num_ctx": 1024}})
    asyncio.run(ollama_client.call("llama-guard3:8b", request))
    assert sent["payload"]["options"]["num_ctx"] == 1024


def test_a_prompt_that_fills_num_ctx_is_logged_as_truncated(sent, caplog):
    sent["reply"] = {"message": {"content": "safe"}, "prompt_eval_count": 4090}
    with caplog.at_level(logging.WARNING, logger=ollama_client.__name__):
        asyncio.run(ollama_client.call("llama-guard3:8b", GuardRequest(endpoint="chat", payload={"messages": []})))
    assert "likely truncated" in caplog.text and "num_ctx=4096" in caplog.text


def test_a_normal_prompt_logs_nothing(sent, caplog):
    with caplog.at_level(logging.WARNING, logger=ollama_client.__name__):
        asyncio.run(ollama_client.call("llama-guard3:8b", GuardRequest(endpoint="chat", payload={"messages": []})))
    assert caplog.text == ""
