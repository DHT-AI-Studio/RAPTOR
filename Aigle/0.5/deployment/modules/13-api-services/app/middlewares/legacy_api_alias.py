"""ASGI middleware providing the legacy /api/0.3 and /api/0.4 compatibility aliases.

Both old versions are rewritten to the canonical /api/{version}/ prefix (0.5 today) before routing,
and the response is tagged `Deprecation: true` plus `Link: <canonical path>; rel="successor-version"`.

BF05-27 (27-6): /api/0.4 is aliased too. It was the canonical version before 0.5 and is still what
the MCP reference, the service catalog and several clients use, so it must not start answering 404.
"""
from __future__ import annotations

from urllib.parse import quote

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Legacy prefix -> the first path segments ("groups") that are aliased; None = every group.
# 0.3 only ever had these six groups, so it stays limited to them. 0.4 was the whole canonical
# API, so all its groups are aliased: a group the gateway does not serve still 404s, exactly as
# it does on the canonical path.
LEGACY_VERSIONS: dict[str, tuple[str, ...] | None] = {
    "/api/0.3/": ("chat", "search", "asset", "a2a", "sso", "processing"),
    "/api/0.4/": None,
}


class LegacyApiAliasMiddleware:
    """Rewrites /api/0.3/<group>/* (six groups) and /api/0.4/<any group>/* to the canonical prefix."""

    def __init__(self, app: ASGIApp, canonical_prefix: str) -> None:
        self.app = app
        self.canonical_prefix = canonical_prefix
        # Never alias a version to itself (GATEWAY_API_VERSION=0.4 would rewrite to the same path).
        self.legacy_versions = {p: g for p, g in LEGACY_VERSIONS.items() if p != canonical_prefix}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        legacy_prefix = next((p for p in self.legacy_versions if scope["path"].startswith(p)), None)
        if legacy_prefix is None:
            await self.app(scope, receive, send)
            return

        rest = scope["path"][len(legacy_prefix):]
        group = rest.split("/", 1)[0]
        groups = self.legacy_versions[legacy_prefix]
        if groups is not None and group not in groups:
            await self.app(scope, receive, send)
            return

        canonical_path = self.canonical_prefix + rest
        # ASCII-only: raw_path must be the percent-encoded wire bytes (ASGI spec),
        # and the Link header value below must be latin-1-encodable -- a decoded
        # asset_path/filename can carry any unicode character (e.g. CJK), which
        # would otherwise crash MutableHeaders.append()'s encode("latin-1") for
        # every such request, not just reject the one header.
        quoted_path = quote(canonical_path, safe="/")
        scope = dict(scope)
        scope["path"] = canonical_path
        if scope.get("raw_path"):
            scope["raw_path"] = quoted_path.encode("ascii")

        async def send_with_deprecation_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.append("Deprecation", "true")
                headers.append("Link", f'<{quoted_path}>; rel="successor-version"')
            await send(message)

        await self.app(scope, receive, send_with_deprecation_headers)
