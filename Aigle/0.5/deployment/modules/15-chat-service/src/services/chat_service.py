"""
LangGraph Chat Service with Unified Search Integration.
Moved from module 12 — identical logic, adapted imports.
"""
from __future__ import annotations

import ast
import asyncio
import json
import logging
import operator
import re
import time
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict

import httpx
import opencc
import redis
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# from langchain_ollama import ChatOllama  -- superseded by ChatOpenAI -> module 07, see __init__ below
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from redis.asyncio import Redis

from .llm_guardrail import ainvoke_guarded, is_blocked
from .memory_client import DEFAULT_SESSION_ID, MemoryClient
from .search_service import HybridSearchService

_logger = logging.getLogger(__name__)

# Fire-and-forget background tasks below MUST be kept in a strong reference
# somewhere, or asyncio is free to garbage-collect them mid-flight -- a bare
# asyncio.create_task() with no reference held anywhere else is a well-known
# asyncio pitfall. Found as a real, confirmed bug in the analogous fire-and-
# forget task on Module 26's own side (session_memory.py's extraction
# trigger silently dropped calls with zero log output); this is the same
# pattern applied preventively here too, since _archive_memory below has the
# identical bare-create_task shape.
_background_tasks: set = set()


def _track_background_task(coro) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


# ── Helpers ───────────────────────────────────────────────────────────────────

_s2twp = opencc.OpenCC("s2twp")


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def to_traditional(text: str) -> str:
    return _s2twp.convert(text) if text else text


def _system_first(messages: list) -> list:
    """System prompt first, everything else in conversation order.

    _prepare_context returns [SystemMessage] + other_msgs, but add_messages
    keeps the existing messages in place and appends the new SystemMessage
    last. Module 23 checks messages[-1] as the user's input, so sent as-is it
    would check the whole system prompt -- recent-conversation memory
    included -- and one blocked question would keep blocking later turns.
    """
    system = [m for m in messages if isinstance(m, SystemMessage)]
    return system + [m for m in messages if not isinstance(m, SystemMessage)]


# ── Tools ─────────────────────────────────────────────────────────────────────

# Numeric literals + these operators only -- no names, calls, attribute
# access or subscripting reach _eval_ast_node, so there's no equivalent of
# eval()'s __class__.__base__.__subclasses__()-style sandbox escape, even
# though the LLM-supplied `expression`/`expr` below isn't fully trusted input.
_SAFE_CALC_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_ast_node(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_CALC_OPERATORS:
        return _SAFE_CALC_OPERATORS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_CALC_OPERATORS:
        return _SAFE_CALC_OPERATORS[type(node.op)](_eval_ast_node(node.operand))
    raise ValueError(f"Unsupported expression syntax: {ast.dump(node)}")


def _safe_calculate(expression: str):
    """A calculator tool's `eval()`, without eval()'s arbitrary-code-execution
    risk: only numeric literals and +-*/%**  (with parentheses and unary
    +/-) are reachable, nothing else parses."""
    return _eval_ast_node(ast.parse(expression, mode="eval").body)


@tool
def unified_search_tool(query: str) -> str:
    """搜尋使用者上傳的影片、音訊、圖片與文件內容。問題涉及這些內容時使用；閒聊、常識或計算不需要。query 請給簡短關鍵字，例如「黃仁勳 聽證會」。"""
    return json.dumps({"status": "pending", "query": query}, ensure_ascii=False)


@tool
def get_current_time() -> str:
    """獲取當前時間"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """計算數學表達式"""
    try:
        result = _safe_calculate(expression)
        return f"計算結果: {result}"
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
        return f"計算錯誤: {e!s}"


# ── State ─────────────────────────────────────────────────────────────────────

class SearchResult(TypedDict):
    collection: str
    items: list[dict[str, Any]]


class ConversationMemory(TypedDict):
    timestamp: float
    user_message: str
    assistant_response: str
    search_results: list[SearchResult] | None


class ChatState(TypedDict):
    user_id: str
    session_id: str | None
    messages: Annotated[list, add_messages]
    current_query: str
    search_results: list[SearchResult] | None
    search_triggered: bool
    context_window: list[str]
    long_term_context: list[str]
    session_history_context: list[str]
    final_response: str
    tool_calls_log: list[dict[str, Any]]


# ── Service ───────────────────────────────────────────────────────────────────

class UnifiedChatService:
    """LangGraph RAG chat service with hybrid search and Redis memory."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        redis_client: Redis,
        search_service: HybridSearchService,
        model_name: str = "gemma4:12b",
        temperature: float = 0.7,
        llm_base_url: str = "http://raptor-ai-lifecycle-api:8010/v1",
        num_ctx: int = 262144,
        think: bool = False,
        memory_context_window: int = 5,
        memory_ttl: int = 3600,
        redis_timeout: float = 0.5,
        memory_client: MemoryClient | None = None,
        llm_fallback_base_url: str | None = None,
        guardrail_fallback: bool = True,
        llm_auth: httpx.Auth | None = None,
    ):
        self.http_client = http_client
        self.redis_client = redis_client
        self.search_service = search_service
        self.memory_context_window = memory_context_window
        self.memory_ttl = memory_ttl
        self.redis_timeout = redis_timeout
        self.memory_client = memory_client

        # ChatOpenAI -> module 07 (/v1/chat/completions), not the Ollama daemon
        # directly. Previously this was ChatOllama hitting Ollama's own native
        # API, because Ollama's *own* OpenAI-compat layer silently ignores
        # num_ctx (confirmed live: sending it via /v1/chat/completions, top-level
        # or nested under "options", returns 200 but /api/ps shows the loaded
        # model's context_length unchanged). Module 07 doesn't have that gap --
        # its own /v1/chat/completions accepts num_ctx/think as explicit fields
        # and threads them into Ollama's native /api/chat options, so ChatOpenAI
        # + extra_body is no longer second-best. Routing through 07 also means
        # this is now the same call path 20/25/21 already use, instead of module
        # 15 being the one remaining direct Ollama consumer.
        llm_config: dict[str, Any] = {
            "model": model_name,
            "temperature": temperature,
            "api_key": "not-needed",
            "extra_body": {
                "engine": "ollama",  # model_name isn't MLflow-registered; see /v1's engine fallback
                "num_ctx": num_ctx,
                "think": think,  # was implicitly on via ChatOllama; strip_think_tags() kept as a no-op safety net regardless
            },
        }
        # LLM_BASE_URL normally points at module 23's guardrail proxy, which
        # checks input/output and relays the upstream's response; the fallback
        # client talks to that upstream directly and is only used when module
        # 23 itself fails (see llm_guardrail.py). With a fallback in play, the
        # primary client must not spend its retries on an unreachable module 23.
        self.guardrail_fallback = guardrail_fallback and bool(llm_fallback_base_url)
        primary_config: dict[str, Any] = {
            **llm_config,
            "default_headers": {"X-Raptor-Module": "15"},  # module 23's audit log source
        }
        if self.guardrail_fallback:
            primary_config["max_retries"] = 0
        if llm_base_url:
            primary_config["base_url"] = llm_base_url
        if llm_auth is not None:
            # Service-to-service auth toward module 23 (svc-15-chat, see service_identity.py): the auth
            # swaps the placeholder api_key for a Keycloak service token on every request. Only the
            # primary client carries it; the fallback talks to module 07, which needs no credentials.
            # Same pool limits as the openai SDK's own default client; timeouts stay per-request.
            primary_config["http_async_client"] = httpx.AsyncClient(
                auth=llm_auth,
                limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
            )

        self.tools = [unified_search_tool, calculate, get_current_time]
        self.llm = ChatOpenAI(**primary_config)
        self.llm_with_tools = self._bind_tools(self.llm)
        self.fallback_llm_with_tools = (
            self._bind_tools(ChatOpenAI(**llm_config, base_url=llm_fallback_base_url))
            if llm_fallback_base_url else None
        )

        self.graph = self._build_graph()

    def _bind_tools(self, llm: ChatOpenAI):
        try:
            return llm.bind_tools(self.tools, tool_choice="auto")
        except Exception:  # noqa: BLE001 -- tool_choice kwarg compat fallback; re-raises via the retry call if truly broken
            return llm.bind_tools(self.tools)

    async def _ainvoke_llm(self, messages: list) -> AIMessage:
        return await ainvoke_guarded(
            self.llm_with_tools, self.fallback_llm_with_tools, _system_first(messages),
            passthrough=self.guardrail_fallback,
        )

    # -------------------------------------------------------------------------
    # Old ChatOllama implementation -- commented out, not deleted, for rollback.
    # Talked to the Ollama daemon's native API directly (base_url has no /v1);
    # superseded once module 07 gained num_ctx/think support, see __init__ above.
    # -------------------------------------------------------------------------
    # def __init__(
    #     self,
    #     http_client: httpx.AsyncClient,
    #     redis_client: Redis,
    #     search_service: HybridSearchService,
    #     model_name: str = "Qwen3-14B-AWQ",
    #     temperature: float = 0.7,
    #     llm_base_url: str = "http://<ollama-host>:11434/v1",
    #     num_ctx: int = 32768,
    #     memory_context_window: int = 5,
    #     memory_ttl: int = 3600,
    #     redis_timeout: float = 0.5,
    #     memory_client: Optional[MemoryClient] = None,
    # ):
    #     self.http_client = http_client
    #     self.redis_client = redis_client
    #     self.search_service = search_service
    #     self.memory_context_window = memory_context_window
    #     self.memory_ttl = memory_ttl
    #     self.redis_timeout = redis_timeout
    #     self.memory_client = memory_client
    #
    #     llm_config: Dict[str, Any] = {
    #         "model": model_name,
    #         "temperature": temperature,
    #         "num_ctx": num_ctx,
    #     }
    #     if llm_base_url:
    #         # ChatOllama talks to Ollama's native API (base_url has no /v1)
    #         llm_config["base_url"] = llm_base_url[:-3] if llm_base_url.endswith("/v1") else llm_base_url
    #
    #     self.llm = ChatOllama(**llm_config)
    #     self.tools = [unified_search_tool, calculate, get_current_time]
    #
    #     try:
    #         self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice="auto")
    #     except Exception:
    #         self.llm_with_tools = self.llm.bind_tools(self.tools)
    #
    #     self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(ChatState)
        workflow.add_node("load_memory", self._load_memory)
        workflow.add_node("retrieve_long_term", self._retrieve_long_term)
        workflow.add_node("retrieve_session_history", self._retrieve_session_history)
        workflow.add_node("compact_context", self._compact_context)
        workflow.add_node("prepare_context", self._prepare_context)
        workflow.add_node("call_model", self._call_model)
        workflow.add_node("execute_tools", self._execute_tools)
        workflow.add_node("generate_response", self._generate_response)
        workflow.add_node("save_memory", self._save_memory)
        workflow.add_node("archive_memory", self._archive_memory)
        workflow.set_entry_point("load_memory")
        workflow.add_edge("load_memory", "retrieve_long_term")
        workflow.add_edge("retrieve_long_term", "retrieve_session_history")
        workflow.add_edge("retrieve_session_history", "compact_context")
        workflow.add_edge("compact_context", "prepare_context")
        workflow.add_edge("prepare_context", "call_model")
        workflow.add_conditional_edges(
            "call_model",
            self._should_execute_tools,
            {"execute": "execute_tools", "skip": "save_memory"},
        )
        workflow.add_edge("execute_tools", "generate_response")
        workflow.add_edge("generate_response", "save_memory")
        workflow.add_edge("save_memory", "archive_memory")
        workflow.add_edge("archive_memory", END)
        return workflow.compile()

    def _should_execute_tools(self, state: ChatState) -> Literal["execute", "skip"]:
        last_ai = state["messages"][-1]
        if is_blocked(last_ai):  # guardrail refusal: answer with it, no search
            return "skip"
        if hasattr(last_ai, "tool_calls") and last_ai.tool_calls:
            return "execute"
        if self._should_trigger_search(state.get("current_query", ""), state.get("search_triggered", False)):
            return "execute"
        return "skip"

    async def _execute_tools(self, state: ChatState) -> dict[str, Any]:
        messages = state["messages"]
        last_message = messages[-1]
        current_query = state.get("current_query", "")
        search_results: list = []
        tool_calls_log: list = list(state.get("tool_calls_log", []))

        tool_calls_to_execute = []
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            tool_calls_to_execute.extend(last_message.tool_calls)
        if not tool_calls_to_execute and self._should_trigger_search(current_query, state.get("search_triggered", False)):
            auto_call = {"name": "unified_search_tool", "args": {"query": current_query},
                         "id": "auto_search_" + str(int(time.time())), "type": "tool_call"}
            tool_calls_to_execute.append(auto_call)
            # The model only reads a tool result answering a tool call it (apparently) made.
            messages.append(AIMessage(content="", tool_calls=[auto_call]))

        user_id = state.get("user_id", "")
        user_dict = {"user_id": user_id, "branch_id": user_id}
        for tc in tool_calls_to_execute:
            name = tc.get("name")
            if name == "unified_search_tool":
                await self._execute_search_tool(tc, current_query, messages, search_results, tool_calls_log, user=user_dict)
            elif name == "calculate":
                self._execute_calculate_tool(tc, messages, tool_calls_log)
            elif name == "get_current_time":
                self._execute_time_tool(tc, messages, tool_calls_log)

        return {
            "messages": messages,
            "search_results": search_results,
            "search_triggered": len(search_results) > 0,
            "tool_calls_log": tool_calls_log,
        }

    async def _execute_search_tool(self, tool_call, current_query, messages, search_results, tool_calls_log, user=None):
        tool_name = tool_call.get("name")
        query = tool_call.get("args", {}).get("query", current_query)
        try:
            start_time = time.time()
            search_response = await self.search_service.hybrid_search(
                {"query": query, "top_k": 2, "embedding_type": "text"}, user=user
            )
            execution_time = (time.time() - start_time) * 1000
            results = search_response.get("results", [])
            collection_stats = search_response.get("collection_stats", {})
            sorted_results = sorted(results, key=lambda x: x.get("score", 0), reverse=True)

            search_results.append({
                "collection": "unified", "items": sorted_results,
                "stats": collection_stats, "query": query,
                "original_user_query": current_query,
            })

            messages.append(ToolMessage(
                content=json.dumps({
                    "success": True,
                    "search_query": query,
                    "results": [self._result_for_llm(i, r) for i, r in enumerate(sorted_results[:5], 1)],
                }, ensure_ascii=False, default=str),
                tool_call_id=tool_call.get("id"),
                name=tool_name,
            ))
            tool_calls_log.append({
                "tool": tool_name, "query": query, "results_count": len(sorted_results),
                "execution_time_ms": execution_time,
                "top_score": sorted_results[0].get("score", 0) if sorted_results else 0,
                "status": "success",
            })
        except Exception as e:  # noqa: BLE001 -- hybrid_search backend (opensearch/qdrant/httpx) failure modes vary, already logged
            _logger.error(f"Search tool error: {e}")
            messages.append(ToolMessage(
                content=json.dumps({"success": False, "error": str(e)}, ensure_ascii=False),
                tool_call_id=tool_call.get("id"), name=tool_name,
            ))
            tool_calls_log.append({"tool": tool_name, "query": query, "error": str(e), "status": "error"})

    def _execute_calculate_tool(self, tool_call, messages, tool_calls_log):
        expr = tool_call.get("args", {}).get("expression", "")
        try:
            content = f"計算結果: {_safe_calculate(expr)}"
            status = "success"
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
            content = f"計算錯誤: {e!s}"
            status = "error"
        messages.append(ToolMessage(content=content, tool_call_id=tool_call.get("id"), name=tool_call.get("name")))
        tool_calls_log.append({"tool": tool_call.get("name"), "expression": expr, "result": content, "status": status})

    def _execute_time_tool(self, tool_call, messages, tool_calls_log):
        content = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        messages.append(ToolMessage(content=content, tool_call_id=tool_call.get("id"), name=tool_call.get("name")))
        tool_calls_log.append({"tool": tool_call.get("name"), "result": content, "status": "success"})

    @staticmethod
    def _result_for_llm(rank: int, result: dict[str, Any]) -> dict[str, Any]:
        # what the answer cites (source, time or page, text); ids, paths and URLs only cost tokens
        p = result.get("payload") or {}
        item = {"rank": rank, "score": round(float(result.get("score") or 0), 3),
                "type": p.get("type"), "source": p.get("filename") or p.get("asset_path")}
        if p.get("start_time") is not None or p.get("end_time") is not None:
            item["time_s"] = [p.get("start_time"), p.get("end_time")]
        if p.get("page_numbers"):
            item["pages"] = p.get("page_numbers")
        item["text"] = p.get("text") or p.get("summary") or ""
        return item

    async def _generate_response(self, state: ChatState) -> dict[str, Any]:
        response = await self._ainvoke_llm(state["messages"])
        return {"messages": [response]}

    def _memory_key(self, user_id: str, session_id: str | None = None) -> str:
        return f"chat_memory:{user_id}:{session_id}" if session_id else f"chat_memory:{user_id}"

    async def _load_memory(self, state: ChatState) -> dict[str, Any]:
        memory_key = self._memory_key(state["user_id"], state.get("session_id"))
        try:
            data = await asyncio.wait_for(self.redis_client.get(memory_key), timeout=self.redis_timeout)
            context_window = []
            if data:
                for mem in json.loads(data)[-self.memory_context_window:]:
                    context_window.append(f"用戶: {mem['user_message']}\n助手: {mem['assistant_response']}")
            return {"context_window": context_window}
        except (TimeoutError, redis.RedisError, json.JSONDecodeError, KeyError, TypeError) as e:
            _logger.error(f"Error loading memory: {e}")
            return {"context_window": []}

    async def _retrieve_long_term(self, state: ChatState) -> dict[str, Any]:
        """Pull cross-session facts/preferences from Module 26 (Memory Service).

        Fail open: no memory_client, an unreachable Module 26, or a timeout
        all resolve to an empty list — chat proceeds with whatever short-term
        Redis context it already has.
        """
        if self.memory_client is None:
            return {"long_term_context": []}
        from ..core.config import settings as svc_settings
        try:
            hits = await self.memory_client.search_longterm(
                user_id=state["user_id"],
                query=state.get("current_query", ""),
                top_k=3,
                timeout=svc_settings.MEMORY_RETRIEVE_TIMEOUT,
            )
            long_term_context = [
                f"[{hit.get('frame_type', 'fact')}] {hit.get('text', '')}"
                for hit in hits
                if hit.get("text")
            ]
            return {"long_term_context": long_term_context}
        except Exception as e:  # noqa: BLE001 -- memory_client is fire-and-forget by design, any failure fails open, already logged
            _logger.warning(f"Error retrieving long-term memory (fail open): {e}")
            return {"long_term_context": []}

    async def _retrieve_session_history(self, state: ChatState) -> dict[str, Any]:
        """Semantic search over this session's MemVID archive for turns relevant
        to the current query, reaching further back than the Redis-cached
        MEMORY_CONTEXT_WINDOW turns in context_window.

        Fail open: no memory_client or any Module 26 error resolves to an
        empty list.
        """
        if self.memory_client is None:
            return {"session_history_context": []}
        session_id = state.get("session_id") or DEFAULT_SESSION_ID
        try:
            hits = await self.memory_client.search_session(
                user_id=state.get("user_id", ""),
                session_id=session_id,
                query=state.get("current_query", ""),
                top_k=5,
            )
            session_history_context = [
                f"用戶: {h.get('user_message', '')}\n助手: {h.get('assistant_response', '')}"
                for h in hits
            ]
            return {"session_history_context": session_history_context}
        except Exception as e:  # noqa: BLE001 -- memory_client is fire-and-forget by design, any failure fails open, already logged
            _logger.warning(f"Error retrieving session history (fail open): {e}")
            return {"session_history_context": []}

    async def _compact_context(self, state: ChatState) -> dict[str, Any]:
        """Compact this session's archived history via Module 26 (MV-12).

        Module 26 evaluates its own stored session tokens against
        LLM_CONTEXT_WINDOW_TOKENS and no-ops when under budget, so it's safe
        to call every turn. When it does compact, its summary is prepended to
        context_window. Falls back to local char-based trimming of
        context_window when Module 26 is unavailable, has no session to
        compact, or declines — fails open in every branch.

        `context_window` (Redis-backed local short-term memory, populated by
        `_load_memory`) does not gate whether Module 26 gets called — it can
        lag behind Module 26's own archive (e.g. right after Redis TTL
        expiry, or a session seeded directly into Module 26). The one true
        source for "does this session need compacting" is Module 26's own
        archived token count, so it's always asked regardless of local cache
        state; `context_window` only affects what the fallback trim (below)
        and the summary-prepend step have to work with.
        """
        from ..core.config import settings as svc_settings
        context_window = state.get("context_window", [])
        session_id = state.get("session_id") or DEFAULT_SESSION_ID
        if self.memory_client is not None:
            try:
                result = await self.memory_client.compact_session(
                    user_id=state.get("user_id", ""),
                    session_id=session_id,
                    context_window=svc_settings.LLM_CONTEXT_WINDOW_TOKENS,
                )
                if result and result.get("compacted"):
                    summary = await self.memory_client.get_latest_summary(state.get("user_id", ""), session_id)
                    if summary and summary.get("text"):
                        _logger.info(
                            "compact_context: session=%s compacted via Module 26 (source=%s, %d→%d tokens)",
                            session_id, result.get("source"),
                            result.get("pre_compact_tokens", 0), result.get("post_compact_tokens", 0),
                        )
                        return {"context_window": [f"[歷史摘要]\n{summary['text']}"] + context_window}
            except Exception as exc:  # noqa: BLE001 -- memory_client is fire-and-forget by design, any failure fails open, already logged
                _logger.warning("compact_context: Module 26 call failed (fail open): %s", exc)

        try:
            budget_chars = svc_settings.COMPACT_CONTEXT_BUDGET * 4
            total_chars = sum(len(s) for s in context_window)
            if total_chars <= budget_chars:
                return {}

            trimmed: list[str] = []
            remaining = budget_chars
            for entry in reversed(context_window):
                if remaining <= 0:
                    break
                trimmed.insert(0, entry)
                remaining -= len(entry)

            _logger.warning(
                "compact_context: trimmed context_window from %d to %d entries (%d→%d chars)",
                len(context_window), len(trimmed), total_chars, sum(len(s) for s in trimmed),
            )
            return {"context_window": trimmed}
        except Exception as exc:  # noqa: BLE001 -- local trim fallback, explicit fail-open per method docstring, already logged
            _logger.warning("compact_context failed (fail open): %s", exc)
            return {}

    def _merge_system_prompt(self, existing: str | None, user_query: str | None = None) -> str:
        tool_policy = (
            "你是一個有幫助的 AI 助手。\n\n"
            "【核心職責】\n"
            "- 當用戶詢問與資料庫/檔案/影片/音訊/圖片內容相關的問題，必須優先調用 unified_search_tool 搜尋證據，再作答。\n"
            "- 包含以下情況：詢問某文件/圖片/影片/音訊的內容、要求找資料、引用來源、包含關鍵詞如: search/find/查/找/搜尋/pdf/image/video/audio/document。\n"
            "- 不要在沒搜尋的情況下說「沒有相關資訊」。\n\n"
            "【回答格式要求】\n"
            "- 直接回答用戶的具體問題，用搜尋結果的具體信息支持回答\n"
            "- 必須標記引用來源（文件名、時間戳、頁碼等）和相似度分數\n"
            "- 如果搜尋結果與問題不相關，應明確說明"
        )
        if user_query:
            tool_policy += f"\n\n【當前用戶問題】\n\"{user_query}\"\n"
        if existing and existing.strip():
            return f"{existing.strip()}\n\n【工具使用規則】\n{tool_policy}"
        return tool_policy

    async def _prepare_context(self, state: ChatState) -> dict[str, Any]:
        messages = state.get("messages", [])
        existing_sys = None
        other_msgs = []
        for m in messages:
            if isinstance(m, SystemMessage) and existing_sys is None:
                existing_sys = m.content
            else:
                other_msgs.append(m)

        system_prompt = self._merge_system_prompt(existing_sys, state.get("current_query", ""))
        long_term_context = state.get("long_term_context", [])
        if long_term_context:
            system_prompt += "\n\n【長期記憶】\n" + "\n".join(long_term_context)
        session_history_context = state.get("session_history_context", [])
        if session_history_context:
            system_prompt += "\n\n【相關歷史對話】\n" + "\n".join(session_history_context)
        context_window = state.get("context_window", [])
        if context_window:
            system_prompt += "\n\n【最近對話記錄】\n" + "\n".join(context_window)

        return {"messages": [SystemMessage(content=system_prompt)] + other_msgs}

    async def _call_model(self, state: ChatState) -> dict[str, Any]:
        response = await self._ainvoke_llm(state["messages"])
        return {"messages": [response]}

    def _should_trigger_search(self, user_text: str, already_searched: bool) -> bool:
        if already_searched or not user_text:
            return False
        text = user_text.lower()
        keywords = [
            "search", "find", "查", "找", "搜尋", "來源", "參考",
            "pdf", "document", "doc", "image", "圖片", "video", "影片", "audio", "音訊", "音頻",
        ]
        return any(k in text for k in keywords)  # not "?": the model already decides when a question needs a search

    async def _save_memory(self, state: ChatState) -> dict[str, Any]:
        memory_key = self._memory_key(state["user_id"], state.get("session_id"))
        final_response = ""
        try:
            for msg in reversed(state["messages"]):
                if isinstance(msg, AIMessage):
                    final_response = to_traditional(strip_think_tags(msg.content))
                    break

            if not final_response:
                _logger.warning("empty assistant reply, not saved to memory")
                return {"final_response": ""}
            memory_item: ConversationMemory = {
                "timestamp": time.time(),
                "user_message": state["current_query"],
                "assistant_response": final_response,
                "search_results": state.get("search_results"),
            }

            existing_data = await asyncio.wait_for(self.redis_client.get(memory_key), timeout=self.redis_timeout)
            memories = json.loads(existing_data) if existing_data else []
            memories.append(memory_item)
            memories = memories[-self.memory_context_window:]

            await asyncio.wait_for(
                self.redis_client.setex(memory_key, self.memory_ttl, json.dumps(memories, ensure_ascii=False, default=str)),
                timeout=self.redis_timeout,
            )
            return {"final_response": final_response}
        except (TimeoutError, redis.RedisError, json.JSONDecodeError, TypeError, AttributeError) as e:
            _logger.error(f"Error saving memory: {e}")
            return {"final_response": strip_think_tags(final_response)}

    async def _archive_memory(self, state: ChatState) -> dict[str, Any]:
        """Fire-and-forget archive of this turn to Module 26 (Memory Service).

        Cross-session persistence is a bonus on top of Redis, not a
        requirement — never await the call or let it affect the response.
        """
        if self.memory_client is None or not state.get("final_response"):
            return {}
        _track_background_task(self.memory_client.append_turn(
            user_id=state["user_id"],
            session_id=state.get("session_id"),
            user_message=state.get("current_query", ""),
            assistant_response=state.get("final_response", ""),
            search_results=state.get("search_results"),
            tool_calls=state.get("tool_calls_log"),
        ))
        return {}

    async def chat(
        self,
        user_id: str,
        message: str,
        history: list[dict[str, str]] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        messages = []
        if history:
            for msg in history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))
        messages.append(HumanMessage(content=message))

        initial_state: ChatState = {
            "user_id": user_id,
            "session_id": session_id,
            "messages": messages,
            "current_query": message,
            "search_results": None,
            "search_triggered": False,
            "context_window": [],
            "long_term_context": [],
            "session_history_context": [],
            "final_response": "",
            "tool_calls_log": [],
        }

        result = await self.graph.ainvoke(initial_state)

        final_response = result.get("final_response", "")
        if not final_response:
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage):
                    final_response = to_traditional(strip_think_tags(msg.content))
                    break

        return {
            "response": final_response,
            "user_id": user_id,
            "search_results": result.get("search_results"),
            "tool_calls": result.get("tool_calls_log", []),
            "search_triggered": result.get("search_triggered", False),
        }

    async def chat_stream(self, user_id: str, message: str, history: list[dict[str, str]] | None = None):
        messages = []
        if history:
            for msg in history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))
        messages.append(HumanMessage(content=message))
        initial_state: ChatState = {
            "user_id": user_id, "messages": messages, "current_query": message,
            "search_results": None, "search_triggered": False,
            "context_window": [], "long_term_context": [], "session_history_context": [],
            "final_response": "", "tool_calls_log": [],
        }
        async for event in self.graph.astream(initial_state):
            yield event
