# agent_protocol/peer_endpoint.py
"""BF05-8: validate the endpoint a peer agent registers before it is stored and served to others.

GET /a2a/agents hands every registered endpoint to other callers, so an endpoint pointing at an
internal address (Redis, Keycloak, a sub-agent, the cloud metadata service) would advertise that
address as a trusted peer. Only http/https are accepted, and every address the host name resolves
to must be a public one: a name that resolves to both a public and a private address is refused.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit

ALLOWED_SCHEMES = frozenset({"http", "https"})


class InvalidPeerEndpoint(ValueError):
    """The endpoint is not an http(s) URL on a public address."""


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # drop an IPv6 zone id
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def _resolve(host: str, port: int) -> set[str]:
    """Every address `host` resolves to (a seam for tests, which replace DNS)."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return {info[4][0] for info in infos}


async def validate_peer_endpoint(endpoint: str) -> None:
    """Raise InvalidPeerEndpoint unless `endpoint` is an http(s) URL whose host resolves only to
    public addresses. The check runs at registration; delegation does not read the registry today,
    so nothing connects to the endpoint later where DNS could answer differently."""
    try:
        parts = urlsplit(endpoint.strip())
        port = parts.port  # raises ValueError on a malformed port
    except ValueError as exc:
        raise InvalidPeerEndpoint("endpoint is not a valid URL") from exc
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise InvalidPeerEndpoint(f"endpoint scheme must be one of {sorted(ALLOWED_SCHEMES)}")
    host = parts.hostname
    if not host:
        raise InvalidPeerEndpoint("endpoint has no host")
    if parts.username is not None or parts.password is not None:
        raise InvalidPeerEndpoint("endpoint must not contain credentials")

    try:
        addresses = await _resolve(host, port or (443 if parts.scheme.lower() == "https" else 80))
    except (socket.gaierror, UnicodeError) as exc:
        raise InvalidPeerEndpoint("endpoint host does not resolve") from exc
    if not addresses or not all(_is_public(a) for a in addresses):
        raise InvalidPeerEndpoint("endpoint must resolve only to public addresses")
