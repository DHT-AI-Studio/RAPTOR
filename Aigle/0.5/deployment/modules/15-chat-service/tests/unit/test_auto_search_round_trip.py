"""Keyword-triggered search must reach the LLM as a full tool round-trip, and an empty reply is never saved."""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434/v1")

_MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(_MODULE_ROOT, "src"))
sys.path.insert(0, _MODULE_ROOT)

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.services.chat_service import UnifiedChatService


class _Search:
    async def hybrid_search(self, params, user=None):
        return {"results": [{"score": 0.9, "payload": {"type": "video", "text": "黃仁勳承認疏失"}}], "collection_stats": {}}


def _service():
    svc = SimpleNamespace(search_service=_Search(), memory_client=None)
    for name in ("_should_trigger_search", "_execute_search_tool", "_execute_calculate_tool",
                 "_execute_time_tool", "_result_for_llm"):
        setattr(svc, name, getattr(UnifiedChatService, name).__get__(svc))
    return svc


def _state(last_ai):
    return {"messages": [HumanMessage(content="幫我查黃仁勳在聽證會上說了什麼"), last_ai],
            "current_query": "幫我查黃仁勳在聽證會上說了什麼", "user_id": "u1", "search_triggered": False,
            "tool_calls_log": []}


@pytest.mark.asyncio
async def test_auto_search_adds_the_tool_call_its_result_answers():
    svc = _service()
    out = await UnifiedChatService._execute_tools(svc, _state(AIMessage(content="我不知道")))
    msgs = out["messages"]
    call, result = msgs[-2], msgs[-1]
    assert isinstance(call, AIMessage) and call.tool_calls[0]["name"] == "unified_search_tool"
    assert isinstance(result, ToolMessage) and result.tool_call_id == call.tool_calls[0]["id"]
    assert out["search_triggered"] is True


@pytest.mark.asyncio
async def test_a_model_tool_call_is_not_duplicated():
    svc = _service()
    own = AIMessage(content="", tool_calls=[{"name": "unified_search_tool", "args": {"query": "x"}, "id": "c1"}])
    msgs = (await UnifiedChatService._execute_tools(svc, _state(own)))["messages"]
    assert [type(m).__name__ for m in msgs] == ["HumanMessage", "AIMessage", "ToolMessage"]
    assert msgs[-1].tool_call_id == "c1"


@pytest.mark.asyncio
async def test_empty_reply_is_not_saved_to_memory_or_archived():
    class _Redis:
        async def get(self, key):
            raise AssertionError("memory must not be touched for an empty reply")

    svc = SimpleNamespace(redis_client=_Redis(), redis_timeout=1, memory_context_window=10, memory_ttl=60,
                          memory_client=SimpleNamespace(append_turn=lambda **kw: (_ for _ in ()).throw(AssertionError)))
    svc._memory_key = lambda u, s=None: f"chat:{u}"
    state = {"user_id": "u1", "session_id": None, "current_query": "q",
             "messages": [HumanMessage(content="q"), AIMessage(content="")]}
    assert await UnifiedChatService._save_memory(svc, state) == {"final_response": ""}
    assert await UnifiedChatService._archive_memory(svc, {**state, "final_response": ""}) == {}


def test_search_results_reach_the_model_without_ids_paths_or_urls():
    result = {"id": "x" * 64, "score": 0.91234, "payload": {
        "chunk_id": "c" * 64, "version_id": "v" * 64, "type": "videos", "filename": "news.mp4",
        "asset_path": "video/mp4/news", "start_time": 12.0, "end_time": 20.5, "status": "active",
        "asset_url": "https://s3.example/x?X-Amz-Signature=abc", "text": "黃仁勳承認疏失"}}
    assert UnifiedChatService._result_for_llm(1, result) == {
        "rank": 1, "score": 0.912, "type": "videos", "source": "news.mp4", "time_s": [12.0, 20.5],
        "text": "黃仁勳承認疏失"}


@pytest.mark.parametrize("text,expected", [
    ("你好嗎？", False), ("台灣的首都是哪裡?", False), ("你住在哪裡", False), ("幫我找台積電的影片", True), ("search the pdf", True)])
def test_a_question_mark_alone_does_not_force_a_search(text, expected):
    assert _service()._should_trigger_search(text, already_searched=False) is expected
