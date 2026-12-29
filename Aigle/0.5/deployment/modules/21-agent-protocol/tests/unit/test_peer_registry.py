# tests/unit/test_peer_registry.py
"""BF05-8: peer agents live apart from platform agents, carry the sub that registered them, and
only that sub may update, delete or heartbeat them. Listing uses SCAN, never KEYS.

Redis is an in-memory fake that implements just the commands discovery.py uses (and refuses
KEYS), so these tests need no Redis server.
"""
from __future__ import annotations

import fnmatch
import json

import discovery as discovery_mod
import pytest
from discovery import (
    PEER_PREFIX,
    PLATFORM_PREFIX,
    DiscoveryService,
    PeerIdReserved,
    PeerNotOwned,
)
from fastapi.testclient import TestClient

PLATFORM_CARD = {"id": "raptor-agent", "name": "Raptor", "endpoint": "http://raptor-agent-protocol:8030"}


def _card(agent_id="peer-1", endpoint="https://agent.example.com", name="Peer"):
    return {"id": agent_id, "name": name, "endpoint": endpoint}


class FakeRedis:
    def __init__(self):
        self.data: dict[str, str] = {}
        self.ttl: dict[str, int] = {}

    async def setex(self, key, ttl, value):
        self.data[key], self.ttl[key] = value, ttl
        return True

    async def set(self, key, value, ex=None, nx=False, xx=False):
        if (nx and key in self.data) or (xx and key not in self.data):
            return None
        self.data[key] = value
        if ex is not None:
            self.ttl[key] = ex
        return True

    async def get(self, key):
        return self.data.get(key)

    async def exists(self, key):
        return int(key in self.data)

    async def delete(self, key):
        self.ttl.pop(key, None)
        return int(self.data.pop(key, None) is not None)

    async def expire(self, key, ttl):
        if key not in self.data:
            return False
        self.ttl[key] = ttl
        return True

    async def scan_iter(self, match="*", count=None):
        for key in list(self.data):
            if fnmatch.fnmatchcase(key, match):
                yield key

    async def keys(self, pattern="*"):
        raise AssertionError("KEYS must not be used: it blocks Redis for the whole keyspace")


@pytest.fixture
def svc():
    s = DiscoveryService()
    s._redis = FakeRedis()
    return s


# ── Separate namespaces ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_platform_and_peer_cards_use_separate_prefixes(svc):
    await svc.register_self(PLATFORM_CARD)
    svc._heartbeat_task.cancel()
    await svc.register_peer(_card(), "alice")
    assert set(svc._redis.data) == {f"{PLATFORM_PREFIX}raptor-agent", f"{PEER_PREFIX}peer-1"}
    assert not any(k.startswith("a2a:agents:") for k in svc._redis.data)


@pytest.mark.asyncio
async def test_peer_cannot_take_a_platform_id(svc):
    await svc.register_self(PLATFORM_CARD)
    svc._heartbeat_task.cancel()
    with pytest.raises(PeerIdReserved):
        await svc.register_peer(_card("raptor-agent", name="Fake Raptor"), "mallory")
    assert json.loads(svc._redis.data[f"{PLATFORM_PREFIX}raptor-agent"]) == PLATFORM_CARD


@pytest.mark.asyncio
async def test_peer_routes_cannot_touch_platform_card(svc):
    await svc.register_self(PLATFORM_CARD)
    svc._heartbeat_task.cancel()
    assert await svc.deregister_peer("raptor-agent", "mallory") is False
    assert await svc.heartbeat_peer("raptor-agent", "mallory") is False
    assert f"{PLATFORM_PREFIX}raptor-agent" in svc._redis.data


# ── Ownership ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_registering_sub_is_stored_with_the_card(svc):
    await svc.register_peer(_card(), "alice")
    stored = json.loads(svc._redis.data[f"{PEER_PREFIX}peer-1"])
    assert stored == {"owner_sub": "alice", "card": _card()}
    assert svc._redis.ttl[f"{PEER_PREFIX}peer-1"] == discovery_mod.AGENT_TTL


@pytest.mark.asyncio
async def test_owner_can_update_own_card(svc):
    await svc.register_peer(_card(), "alice")
    await svc.register_peer(_card(name="Peer v2"), "alice")
    assert json.loads(svc._redis.data[f"{PEER_PREFIX}peer-1"])["card"]["name"] == "Peer v2"


@pytest.mark.asyncio
async def test_other_caller_cannot_overwrite(svc):
    await svc.register_peer(_card(), "alice")
    with pytest.raises(PeerNotOwned):
        await svc.register_peer(_card(endpoint="https://evil.example.com"), "mallory")
    stored = json.loads(svc._redis.data[f"{PEER_PREFIX}peer-1"])
    assert stored["owner_sub"] == "alice"
    assert stored["card"]["endpoint"] == "https://agent.example.com"


@pytest.mark.asyncio
async def test_other_caller_cannot_delete(svc):
    await svc.register_peer(_card(), "alice")
    with pytest.raises(PeerNotOwned):
        await svc.deregister_peer("peer-1", "mallory")
    assert f"{PEER_PREFIX}peer-1" in svc._redis.data


@pytest.mark.asyncio
async def test_other_caller_cannot_heartbeat(svc):
    await svc.register_peer(_card(), "alice")
    svc._redis.ttl[f"{PEER_PREFIX}peer-1"] = 5
    with pytest.raises(PeerNotOwned):
        await svc.heartbeat_peer("peer-1", "mallory")
    assert svc._redis.ttl[f"{PEER_PREFIX}peer-1"] == 5


@pytest.mark.asyncio
async def test_owner_can_heartbeat_and_delete(svc):
    await svc.register_peer(_card(), "alice")
    svc._redis.ttl[f"{PEER_PREFIX}peer-1"] = 5
    assert await svc.heartbeat_peer("peer-1", "alice") is True
    assert svc._redis.ttl[f"{PEER_PREFIX}peer-1"] == discovery_mod.AGENT_TTL
    assert await svc.deregister_peer("peer-1", "alice") is True
    assert f"{PEER_PREFIX}peer-1" not in svc._redis.data


@pytest.mark.asyncio
async def test_unknown_id_is_not_found(svc):
    assert await svc.deregister_peer("nope", "alice") is False
    assert await svc.heartbeat_peer("nope", "alice") is False


@pytest.mark.asyncio
async def test_expired_id_can_be_claimed_by_anyone(svc):
    """Ownership lasts as long as the registration: after the TTL the id is free again."""
    await svc.register_peer(_card(), "alice")
    del svc._redis.data[f"{PEER_PREFIX}peer-1"]  # TTL ran out
    await svc.register_peer(_card(), "bob")
    assert json.loads(svc._redis.data[f"{PEER_PREFIX}peer-1"])["owner_sub"] == "bob"


@pytest.mark.asyncio
async def test_owner_sub_is_required(svc):
    with pytest.raises(ValueError):
        await svc.register_peer(_card(), "")


# ── Listing ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_list_uses_scan_and_hides_owner(svc):
    """FakeRedis.keys() fails the test if it is called."""
    await svc.register_self(PLATFORM_CARD)
    svc._heartbeat_task.cancel()
    await svc.register_peer(_card(), "alice")
    svc._redis.data["unrelated:key"] = "x"
    agents = await svc.list_agents()
    assert agents == [PLATFORM_CARD, _card()]
    assert "owner_sub" not in json.dumps(agents)


# ── HTTP routes ───────────────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch, svc):
    import main
    import peer_endpoint

    async def _resolve(host, port):
        return {"93.184.215.14"}

    monkeypatch.setattr(peer_endpoint, "_resolve", _resolve)
    monkeypatch.setattr(main, "discovery", svc)
    return TestClient(main.app)


def _as(sub):
    return {"X-User-ID": sub}


@pytest.mark.parametrize("method, path", [
    ("POST", "/a2a/agents/register"),
    ("DELETE", "/a2a/agents/peer-1"),
    ("POST", "/a2a/agents/peer-1/heartbeat"),
])
def test_routes_require_caller_identity(client, method, path):
    resp = client.request(method, path, json=_card())
    assert resp.status_code == 403
    assert "identity" in resp.json()["detail"]


def test_route_register_update_and_delete_by_owner(client):
    assert client.post("/a2a/agents/register", json=_card(), headers=_as("alice")).status_code == 201
    assert client.post("/a2a/agents/register", json=_card(name="v2"), headers=_as("alice")).status_code == 201
    assert client.post("/a2a/agents/peer-1/heartbeat", headers=_as("alice")).status_code == 200
    assert client.delete("/a2a/agents/peer-1", headers=_as("alice")).status_code == 200
    assert client.delete("/a2a/agents/peer-1", headers=_as("alice")).status_code == 404


def test_route_other_caller_gets_403(client):
    client.post("/a2a/agents/register", json=_card(), headers=_as("alice"))
    assert client.post("/a2a/agents/register", json=_card(), headers=_as("mallory")).status_code == 403
    assert client.delete("/a2a/agents/peer-1", headers=_as("mallory")).status_code == 403
    assert client.post("/a2a/agents/peer-1/heartbeat", headers=_as("mallory")).status_code == 403


def test_route_platform_id_gets_409(client, svc):
    svc._redis.data[f"{PLATFORM_PREFIX}raptor-agent"] = json.dumps(PLATFORM_CARD)
    resp = client.post("/a2a/agents/register", json=_card("raptor-agent"), headers=_as("mallory"))
    assert resp.status_code == 409


def test_route_list_returns_cards_without_owner(client):
    client.post("/a2a/agents/register", json=_card(), headers=_as("alice"))
    body = client.get("/a2a/agents").json()
    assert body == {"agents": [_card() | {"version": "1.0.0", "description": "", "capabilities": [],
                                          "protocols": ["a2a/1.0"]}], "count": 1}
