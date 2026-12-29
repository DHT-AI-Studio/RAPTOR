# agent_protocol/discovery.py

import asyncio
import json
import logging
import os
from datetime import datetime, timezone

import redis.asyncio as aioredis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

# agent.delegate: an agent's card name -> its logical name in pipeline.get_agent_urls()
_CARD_NAMES = {"vector_search_agent": "vector", "keyword_search_agent": "keyword", "graphrag_agent": "graphrag",
               "tkg_agent": "tkg", "reranker_agent": "reranker", "people_search_agent": "people"}

_host = os.getenv("REDIS_HOST", "raptor-redis-standalone")
_port = os.getenv("REDIS_PORT", "6379")
_db   = os.getenv("REDIS_DB", "0")
_pw   = os.getenv("REDIS_PASSWORD", "")
_auth = f":{_pw}@" if _pw else "@"
REDIS_URL = f"redis://{_auth}{_host}:{_port}/{_db}"
AGENT_TTL  = int(os.getenv("AGENT_TTL", "300"))   # Redis key TTL (seconds)
_HEARTBEAT = int(AGENT_TTL * 0.8)                  # re-register at 80% of TTL

# BF05-8: the platform's own card and caller-registered peers live under separate prefixes, so a
# peer can never overwrite or delete a platform card. Peer values are {"owner_sub", "card"}: the
# Keycloak sub that registered the card is stored with it and must match on update/delete/heartbeat.
PLATFORM_PREFIX = "a2a:platform:"
PEER_PREFIX     = "a2a:peers:"


class PeerRegistryError(Exception):
    """A peer registry request that is refused (mapped to an HTTP status by app/main.py)."""


class PeerIdReserved(PeerRegistryError):
    """The id belongs to a platform agent."""


class PeerNotOwned(PeerRegistryError):
    """The peer card was registered by another caller."""


class DiscoveryService:
    """Agent discovery backed by Redis: platform cards under a2a:platform:{id}, peers under
    a2a:peers:{id}."""

    AGENT_TTL = AGENT_TTL

    def __init__(self):
        self._redis:          aioredis.Redis | None  = None
        self._agent_card:     dict | None            = None
        self._heartbeat_task: asyncio.Task | None    = None

    async def start(self):
        self._redis = await aioredis.from_url(REDIS_URL, decode_responses=True)

    async def stop(self):
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        if self._redis:
            await self._redis.aclose()

    # ── Registration ────────────────────────────────────────────────────────

    async def register_self(self, agent_card: dict) -> None:
        self._agent_card = agent_card
        agent_id = agent_card.get("id", "unknown")
        key = f"{PLATFORM_PREFIX}{agent_id}"
        await self._redis.setex(key, AGENT_TTL, json.dumps(agent_card))
        logger.info(f"Registered self as agent: {agent_id}")
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(_HEARTBEAT)
            if self._agent_card:
                try:
                    await self.register_self(self._agent_card)
                    logger.debug("Heartbeat: re-registered self in Redis")
                except (RedisError, TypeError) as exc:
                    logger.warning(f"Heartbeat: re-registration failed: {exc}")

    # ── External agent registration ──────────────────────────────────────────

    async def _owned_peer(self, agent_id: str, owner_sub: str) -> dict | None:
        """The stored peer record, or None when there is none; PeerNotOwned when another caller
        registered it."""
        raw = await self._redis.get(f"{PEER_PREFIX}{agent_id}")
        if raw is None:
            return None
        record = json.loads(raw)
        if record.get("owner_sub") != owner_sub:
            raise PeerNotOwned(agent_id)
        return record

    async def register_peer(self, agent_card: dict, owner_sub: str) -> None:
        """Register or update a peer card on behalf of `owner_sub`.

        A new id is claimed with SET NX, so two callers racing for a free id cannot both win; an
        existing id is updated only by the caller that registered it."""
        agent_id = agent_card.get("id")
        if not agent_id:
            raise ValueError("agent_card must have an 'id' field")
        if not owner_sub:
            raise ValueError("owner_sub is required")
        if await self._redis.exists(f"{PLATFORM_PREFIX}{agent_id}"):
            raise PeerIdReserved(agent_id)

        key = f"{PEER_PREFIX}{agent_id}"
        value = json.dumps({"owner_sub": owner_sub, "card": agent_card})
        if not await self._redis.set(key, value, ex=AGENT_TTL, nx=True):
            # taken: only its owner may update it (PeerNotOwned otherwise)
            updated = (await self._owned_peer(agent_id, owner_sub) is not None
                       and await self._redis.set(key, value, ex=AGENT_TTL, xx=True))
            # it expired meanwhile: claim it as a new registration, unless someone else just did
            if not updated and not await self._redis.set(key, value, ex=AGENT_TTL, nx=True):
                raise PeerNotOwned(agent_id)
        logger.info(f"Registered peer agent: {agent_id}")

    async def deregister_peer(self, agent_id: str, owner_sub: str) -> bool:
        if await self._owned_peer(agent_id, owner_sub) is None:
            return False
        deleted = await self._redis.delete(f"{PEER_PREFIX}{agent_id}")
        logger.info(f"Deregistered peer agent: {agent_id} (found={bool(deleted)})")
        return bool(deleted)

    async def heartbeat_peer(self, agent_id: str, owner_sub: str) -> bool:
        if await self._owned_peer(agent_id, owner_sub) is None:
            return False
        refreshed = await self._redis.expire(f"{PEER_PREFIX}{agent_id}", AGENT_TTL)
        logger.debug(f"Heartbeat peer agent: {agent_id} (found={bool(refreshed)})")
        return bool(refreshed)

    # ── Listing ─────────────────────────────────────────────────────────────

    async def list_agents(self) -> list:
        """Platform cards, then peer cards (without their owner_sub). SCAN, not KEYS: KEYS blocks
        Redis for the whole keyspace walk."""
        agents = []
        async for key in self._redis.scan_iter(match=f"{PLATFORM_PREFIX}*", count=100):
            raw = await self._redis.get(key)
            if raw:
                agents.append(json.loads(raw))
        async for key in self._redis.scan_iter(match=f"{PEER_PREFIX}*", count=100):
            raw = await self._redis.get(key)
            if raw:
                card = json.loads(raw).get("card")
                if isinstance(card, dict):
                    agents.append(card)
        return agents

    # ── Delegation ───────────────────────────────────────────────────────────

    async def delegate(self, task, payload: dict, target_agent_id: str | None) -> dict:
        """Hand a task to one of the A2A sub-agents and return its result (MTR-25 wired this up -- it
        used to only answer "accepted"). target_agent_id: a logical name (vector, keyword, graphrag, tkg,
        reranker, people) or the agent's card name (people_search_agent, ...). The task is `payload`, or
        `task` itself when it is an object, or {"query": task} when it is text. PeopleAgent gets the
        caller's bearer token, as in the pipeline."""
        from memory_client import get_auth_token
        from models import (
            BM25SearchRequest,
            GraphRAGRequest,
            PeopleSearchRequest,
            RerankerRequest,
            TKGRequest,
            VectorSearchRequest,
        )
        from pipeline import _call_agent, get_agent_urls

        _REQUESTS = {"vector": VectorSearchRequest, "keyword": BM25SearchRequest, "graphrag": GraphRAGRequest,
                     "tkg": TKGRequest, "reranker": RerankerRequest, "people": PeopleSearchRequest}

        stamp = datetime.now(timezone.utc).isoformat()
        logical = _CARD_NAMES.get(target_agent_id or "", target_agent_id)
        urls = get_agent_urls()
        if logical not in urls:
            return {"status": "rejected", "task": task, "target_agent_id": target_agent_id, "timestamp": stamp,
                    "reason": f"target_agent_id must be one of {sorted(urls)} or their card names"}
        body = dict(payload or (task if isinstance(task, dict) else {"query": task}))
        if logical == "people" and not body.get("auth"):
            body["auth"] = get_auth_token() or None
        request = _REQUESTS[logical].model_validate(body)       # pydantic ValidationError -> INVALID_PARAMS
        raw = await _call_agent(urls[logical], request, request_id=f"delegate-{logical}")
        return {"status": "completed" if raw else "failed", "task": task, "target_agent_id": target_agent_id,
                "timestamp": stamp, "result": json.loads(raw) if raw else None}

    # ── Query — runs the full RAG pipeline ──────────────────────────────────

    async def query(self, query_str: str, params: dict) -> dict:
        from pipeline import run_rag_pipeline
        top_k      = int(params.get("top_k", 5))
        request_id = params.get("request_id")
        result = await run_rag_pipeline(
            query_str,
            top_k=top_k,
            request_id=request_id,
            user_id=str(params.get("user_id", "")),
            branch_id=str(params.get("branch_id", "")),
            session_id=str(params.get("session_id", "")),
        )
        return result.model_dump()
