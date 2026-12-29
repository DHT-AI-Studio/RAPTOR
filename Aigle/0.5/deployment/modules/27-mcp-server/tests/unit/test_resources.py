from unittest.mock import AsyncMock, MagicMock

import pytest
from app.context import current_bearer
from app.resources import raptor_resources
from app.services.raptor_client import RaptorClient
from mcp.server.fastmcp import FastMCP


@pytest.fixture
def token_manager():
    return AsyncMock()


@pytest.fixture
def calls(monkeypatch):
    seen = []

    async def fake_get_json(self, path, params=None, tool_name="", timeout=0):
        seen.append((self._token, path))
        return {"commits": [{"asset_path": "video/mp4/輝達 a", "version_id": "v1"}]}

    monkeypatch.setattr(RaptorClient, "get_json", fake_get_json)
    return seen


def _server(monkeypatch, transport, token_manager):
    mcp = FastMCP("test")
    raptor_resources.register(mcp)
    ctx = MagicMock()
    ctx.request_context.lifespan_context = {
        "settings": MagicMock(transport=transport, api_gateway_url="http://gateway/api/0.5"),
        "token_manager": token_manager,
    }
    monkeypatch.setattr(mcp, "get_context", lambda: ctx)
    return mcp


async def _read(mcp, uri, bearer):
    reset = current_bearer.set(bearer)
    try:
        return list(await mcp.read_resource(uri))
    finally:
        current_bearer.reset(reset)


@pytest.mark.asyncio
async def test_assets_list_uses_caller_jwt(monkeypatch, token_manager, calls):
    mcp = _server(monkeypatch, "http", token_manager)

    contents = await _read(mcp, "raptor://assets", "caller-jwt")

    assert calls == [("caller-jwt", "/asset/users/commits")]
    assert '"resource_uri": "raptor://assets/video%2Fmp4%2F%E8%BC%9D%E9%81%94%20a/v1"' in contents[0].content
    token_manager.get_server_token.assert_not_called()


@pytest.mark.asyncio
async def test_asset_version_uses_caller_jwt(monkeypatch, token_manager, calls):
    mcp = _server(monkeypatch, "http", token_manager)

    await _read(mcp, "raptor://assets/report/v1", "caller-jwt")

    assert calls == [("caller-jwt", "/asset/filedownload/report/v1")]


@pytest.mark.asyncio
async def test_asset_uri_from_list_round_trips(monkeypatch, token_manager, calls):
    mcp = _server(monkeypatch, "http", token_manager)

    await _read(mcp, "raptor://assets/video%2Fmp4%2F%E8%BC%9D%E9%81%94%20a/v1", "caller-jwt")

    assert calls == [("caller-jwt", "/asset/filedownload/video/mp4/輝達 a/v1")]


@pytest.mark.asyncio
async def test_agent_token_resolves_before_reading(monkeypatch, token_manager, calls):
    token_manager.get_valid_keycloak_token.return_value = "agent-keycloak-token"
    mcp = _server(monkeypatch, "http", token_manager)

    await _read(mcp, "raptor://assets", "mcp-agent-abc")

    assert calls == [("agent-keycloak-token", "/asset/users/commits")]


@pytest.mark.asyncio
async def test_http_without_bearer_is_rejected(monkeypatch, token_manager, calls):
    mcp = _server(monkeypatch, "http", token_manager)

    with pytest.raises(Exception, match="caller JWT"):
        await _read(mcp, "raptor://assets", None)

    assert calls == []
    token_manager.get_server_token.assert_not_called()


@pytest.mark.asyncio
async def test_stdio_uses_own_account(monkeypatch, token_manager, calls):
    token_manager.get_server_token.return_value = "own-account-token"
    mcp = _server(monkeypatch, "stdio", token_manager)

    await _read(mcp, "raptor://assets", None)

    assert calls == [("own-account-token", "/asset/users/commits")]


@pytest.mark.asyncio
async def test_capabilities_needs_no_token(monkeypatch, token_manager, calls):
    mcp = _server(monkeypatch, "http", token_manager)

    contents = await _read(mcp, "raptor://capabilities", None)

    assert "VideoRAG" in contents[0].content
    assert calls == []


@pytest.mark.asyncio
async def test_injected_client_is_used_like_tools(monkeypatch):
    mcp = FastMCP("test")
    raptor_resources.register(mcp)
    client = AsyncMock()
    client.get_json.return_value = {"commits": []}
    ctx = MagicMock()
    ctx.request_context.lifespan_context = {"raptor_client": client}
    monkeypatch.setattr(mcp, "get_context", lambda: ctx)

    await _read(mcp, "raptor://assets", None)

    client.get_json.assert_awaited_once_with(
        "/asset/users/commits", params={"page": 1, "page_size": 100}, tool_name="raptor://assets")
