# tests/unit/test_peer_endpoint.py
"""BF05-8: a peer agent's endpoint must be http(s) and resolve only to public addresses.

DNS is replaced by a fake resolver, so these tests need no network.
"""
from __future__ import annotations

import socket
from unittest.mock import AsyncMock, patch

import peer_endpoint
import pytest
from fastapi.testclient import TestClient
from main import app  # path set up by tests/conftest.py
from peer_endpoint import InvalidPeerEndpoint, validate_peer_endpoint

PUBLIC_V4 = "93.184.215.14"
PUBLIC_V6 = "2606:2800:21f:cb07:6820:80da:af6b:8b2c"


@pytest.fixture
def dns(monkeypatch):
    """Replace peer_endpoint._resolve: host -> the addresses it resolves to (unknown host fails)."""
    mapping: dict[str, list[str]] = {}

    async def _resolve(host, port):
        if host not in mapping:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return set(mapping[host])

    monkeypatch.setattr(peer_endpoint, "_resolve", _resolve)
    return mapping


# ── validate_peer_endpoint ────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [
    "https://agent.example.com",
    "http://agent.example.com:8080/a2a",
    "HTTPS://agent.example.com",
])
async def test_public_http_and_https_are_accepted(dns, endpoint):
    dns["agent.example.com"] = [PUBLIC_V4, PUBLIC_V6]
    await validate_peer_endpoint(endpoint)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [
    "ftp://agent.example.com",
    "file:///etc/passwd",
    "gopher://agent.example.com",
    "agent.example.com",          # no scheme
    "javascript:alert(1)",
])
async def test_other_schemes_are_rejected(dns, endpoint):
    dns["agent.example.com"] = [PUBLIC_V4]
    with pytest.raises(InvalidPeerEndpoint, match="scheme"):
        await validate_peer_endpoint(endpoint)


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [
    "127.0.0.1",          # loopback
    "10.0.0.5",           # private
    "172.18.0.4",         # private (Docker bridge)
    "192.168.1.10",       # private
    "169.254.169.254",    # link-local (cloud metadata)
    "100.64.0.1",         # shared address space (CGNAT)
    "0.0.0.0",            # unspecified
    "224.0.0.1",          # multicast
    "::1",                # IPv6 loopback
    "fd00::1",            # IPv6 unique local
    "fe80::1",            # IPv6 link-local
    "::ffff:10.0.0.5",    # IPv4-mapped private
])
async def test_non_public_addresses_are_rejected(dns, address):
    dns["agent.example.com"] = [address]
    with pytest.raises(InvalidPeerEndpoint, match="public"):
        await validate_peer_endpoint("https://agent.example.com")


@pytest.mark.asyncio
async def test_ip_literal_is_checked_too(dns):
    dns["10.0.0.5"] = ["10.0.0.5"]
    with pytest.raises(InvalidPeerEndpoint, match="public"):
        await validate_peer_endpoint("http://10.0.0.5:8030")


@pytest.mark.asyncio
async def test_internal_docker_name_is_rejected(dns):
    """The platform's own internal names resolve to Docker-network addresses."""
    dns["raptor-redis-standalone"] = ["172.18.0.9"]
    with pytest.raises(InvalidPeerEndpoint, match="public"):
        await validate_peer_endpoint("http://raptor-redis-standalone:6379")


@pytest.mark.asyncio
async def test_mixed_public_and_private_answer_is_rejected(dns):
    """Every resolved address must be public, not just the first."""
    dns["agent.example.com"] = [PUBLIC_V4, "10.0.0.5"]
    with pytest.raises(InvalidPeerEndpoint, match="public"):
        await validate_peer_endpoint("https://agent.example.com")


@pytest.mark.asyncio
async def test_unresolvable_host_is_rejected(dns):
    with pytest.raises(InvalidPeerEndpoint, match="resolve"):
        await validate_peer_endpoint("https://does-not-exist.example")


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint, reason", [
    ("https://", "no host"),
    ("https://user:pw@agent.example.com", "credentials"),
    ("https://agent.example.com:notaport", "valid URL"),
])
async def test_malformed_endpoints_are_rejected(dns, endpoint, reason):
    dns["agent.example.com"] = [PUBLIC_V4]
    with pytest.raises(InvalidPeerEndpoint, match=reason):
        await validate_peer_endpoint(endpoint)


# ── POST /a2a/agents/register ─────────────────────────────────────────────────

_CARD = {"id": "peer-1", "name": "Peer", "endpoint": "https://agent.example.com"}
_AS_ALICE = {"X-User-ID": "alice-sub"}


def test_register_rejects_private_endpoint_without_storing(dns):
    dns["agent.example.com"] = ["10.0.0.5"]
    with patch("main.discovery.register_peer", new=AsyncMock()) as register:
        resp = TestClient(app).post("/a2a/agents/register", json=_CARD, headers=_AS_ALICE)
    assert resp.status_code == 422
    assert "public" in resp.json()["detail"]
    register.assert_not_awaited()


def test_register_rejects_bad_scheme_without_storing(dns):
    with patch("main.discovery.register_peer", new=AsyncMock()) as register:
        resp = TestClient(app).post("/a2a/agents/register", json={**_CARD, "endpoint": "file:///etc/passwd"},
                                  headers=_AS_ALICE)
    assert resp.status_code == 422
    register.assert_not_awaited()


def test_register_accepts_public_endpoint(dns):
    dns["agent.example.com"] = [PUBLIC_V4]
    with patch("main.discovery.register_peer", new=AsyncMock()) as register:
        resp = TestClient(app).post("/a2a/agents/register", json=_CARD, headers=_AS_ALICE)
    assert resp.status_code == 201
    register.assert_awaited_once()
