"""
Chat's LLM calls to module 23 carry the svc-15-chat service token; the direct fallback does not.

The real ChatOpenAI client is used with httpx.MockTransport standing in for module 23 and for the
direct upstream (same approach as test_llm_guardrail.py). keycloak-api is a MockTransport too.

Run from the 15-chat-service/ directory:
    python -m pytest tests/unit/test_chat_llm_auth.py -v
"""
import os
import sys

os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434/v1")

_MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(_MODULE_ROOT, "src"))
sys.path.insert(0, _MODULE_ROOT)

import httpx
import pytest
from src.core.config import Settings
from src.services import chat_service as chat_service_module
from src.services import service_identity as si
from src.services.chat_service import UnifiedChatService

GUARDRAIL = "http://raptor-guardrail-service:8026/v1"
DIRECT = "http://ollama.test:11434/v1"


def _completion(content: str) -> dict:
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gemma4:12b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class FakeRedis:
    async def get(self, key):
        return None

    async def setex(self, key, ttl, value):
        pass


class FakeSearch:
    async def hybrid_search(self, payload, user=None):
        return {"results": [], "collection_stats": {}}


class Upstreams:
    def __init__(self):
        self.auth_by_host: dict[str, list[str | None]] = {}
        self.guardrail_status = 200

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.auth_by_host.setdefault(request.url.host, []).append(request.headers.get("authorization"))
        if request.url.host == "raptor-guardrail-service":
            if self.guardrail_status != 200:
                return httpx.Response(self.guardrail_status, json={"error": {"message": "x", "type": "guardrail_unavailable"}})
            return httpx.Response(200, json=_completion("from module 23"))
        return httpx.Response(200, json=_completion("from the direct upstream"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    ups = Upstreams()
    settings = Settings(SERVICE_AUTH_CLIENT_SECRET="k" * 40)
    tokens = iter(f"svc-token-{n}" for n in range(1, 50))

    def keycloak(request):
        assert request.url.path == "/admin/keycloak/client/token"
        return httpx.Response(200, json={"access_token": next(tokens), "expires_in": 300})

    monkeypatch.setattr(si, "_transport", httpx.MockTransport(keycloak))
    si.reset_token_cache()
    real = chat_service_module.ChatOpenAI

    def chat_openai(**kwargs):
        # Keep whatever auth the service attached; only the network is replaced.
        client = kwargs.pop("http_async_client", None) or httpx.AsyncClient()
        client._transport = httpx.MockTransport(ups.handler)
        return real(**kwargs, http_async_client=client)

    monkeypatch.setattr(chat_service_module, "ChatOpenAI", chat_openai)
    yield ups, settings
    si.reset_token_cache()


def _service(settings, *, with_auth=True, passthrough=True) -> UnifiedChatService:
    return UnifiedChatService(
        http_client=httpx.AsyncClient(), redis_client=FakeRedis(), search_service=FakeSearch(),
        model_name="gemma4:12b", llm_base_url=GUARDRAIL, llm_fallback_base_url=DIRECT,
        guardrail_fallback=passthrough, num_ctx=1024, think=False,
        llm_auth=si.ServiceTokenAuth(settings) if with_auth else None,
    )


@pytest.mark.asyncio
async def test_module_23_gets_the_service_token(world):
    ups, settings = world
    result = await _service(settings).chat(user_id="u1", message="hi")
    assert result["response"] == "from module 23"
    assert ups.auth_by_host["raptor-guardrail-service"] == ["Bearer svc-token-1"]


@pytest.mark.asyncio
async def test_the_direct_fallback_never_gets_the_service_token(world):
    ups, settings = world
    ups.guardrail_status = 503
    result = await _service(settings).chat(user_id="u1", message="hi")
    assert result["response"] == "from the direct upstream"
    assert ups.auth_by_host["raptor-guardrail-service"] == ["Bearer svc-token-1"]
    assert ups.auth_by_host["ollama.test"] == ["Bearer not-needed"]


@pytest.mark.asyncio
async def test_without_llm_auth_behaviour_is_unchanged(world):
    ups, settings = world
    await _service(settings, with_auth=False).chat(user_id="u1", message="hi")
    assert ups.auth_by_host["raptor-guardrail-service"] == ["Bearer not-needed"]


@pytest.mark.asyncio
async def test_no_secret_yet_falls_back_to_the_placeholder_and_still_chats(world, tmp_path):
    ups, _ = world
    no_secret = Settings(SERVICE_AUTH_SECRET_FILE=str(tmp_path / "missing"))
    result = await _service(no_secret).chat(user_id="u1", message="hi")
    assert result["response"] == "from module 23"
    assert ups.auth_by_host["raptor-guardrail-service"] == ["Bearer not-needed"]
