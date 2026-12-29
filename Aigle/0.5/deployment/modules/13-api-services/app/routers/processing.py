"""
API router for triggering Kafka processing requests.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal

from aiokafka import AIOKafkaProducer  # type: ignore[import]
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from redis.asyncio import Redis  # type: ignore[import]
from redis.exceptions import RedisError

from app.api.dependencies import get_current_user, get_storage_service
from app.core.config import Settings, get_settings
from app.services.kafka_service import KafkaService
from app.services.storage_service import StorageService, User

logger = logging.getLogger(__name__)

router = APIRouter()


class ProcessFileRequest(BaseModel):
    asset_path: str = Field(..., description="The asset_path returned by POST /fileupload.")
    version_id: str = Field(..., description="The version_id returned by POST /fileupload.")
    processing_mode: str | None = Field(None, description="Optional processing mode (e.g., 'ocr' for PDFs).")


def get_kafka_producer(request: Request) -> AIOKafkaProducer:
    """Dependency to get the application's Kafka producer."""
    producer = getattr(request.app.state, "kafka_producer", None)
    if not producer:
        raise RuntimeError("Kafka producer is not initialised")
    return producer


def get_redis_client(request: Request) -> Redis:
    """Dependency to get the application's Redis client."""
    client = getattr(request.app.state, "redis_client", None)
    if not client:
        raise RuntimeError("Redis client is not initialised")
    return client

def combine_key_(key:str, m_type:str)->str:
    return f"{m_type}_orchestrator:{key}"

@router.post(
    "/process-file",
    tags=["Processing"],
    status_code=status.HTTP_200_OK,
    summary="Register an uploaded/failed asset for AI analysis",
    description="""
**VIE01-215 — Register API.** Explicitly triggers AI analysis for an asset previously committed via `POST /fileupload` (status `uploaded`), decoupling upload from analysis.

**Behavior depends on the asset's current status:**
- Not found → `404`
- `unregistered` (content already indexed via deduplication) → flipped to `active` synchronously, no Kafka message published
- `processing` or `active` → `409` (already being analyzed, or already live)
- `uploaded` or `failed` → a Kafka analysis request is published; **status is left unchanged** until the orchestrator that picks up the job calls the internal claim-processing step

Re-registering a `failed` asset re-publishes Kafka; the asset stays `failed` until claimed.
""",
)
async def process_file(
    proc_request: ProcessFileRequest,
    producer: AIOKafkaProducer = Depends(get_kafka_producer),
    current_user: dict[str, Any] = Depends(get_current_user),
    svc: StorageService = Depends(get_storage_service),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    user_id = current_user["sub"]
    user = User(user_id=user_id, branch_id=user_id)

    # The four-branch guard (not_found/conflict/registered/needs_processing)
    # lives in Module 04 -- it owns the status row and the Module 25 call
    # for the "unregistered" fast path. This raises 404/409 straight
    # through when Module 04 returns them.
    register_result = await svc.register_asset(proc_request.asset_path, proc_request.version_id, user)

    if register_result["outcome"] == "registered":
        # "unregistered" -> "active": Module 04 already did the synchronous
        # flip (and the Module 25 call behind it). No Kafka needed.
        return register_result

    # "needs_processing": status is "uploaded" or "failed", left untouched.
    # Publish to Kafka same as before; "processing" is only ever written by
    # the orchestrator that actually claims the job (POST /claim-processing
    # on Module 04), not here.
    kafka_service = KafkaService(producer, settings)
    kafka_result = await kafka_service.send_processing_request(
        upload_result=register_result["metadata"],
        user_id=user_id,
        branch_id=user_id,
        processing_mode=proc_request.processing_mode,
    )
    return kafka_result


@router.get("/cache/{m_type}/{key}", tags=["Processing"], status_code=status.HTTP_200_OK,
            summary="查詢單一檔案的處理進度")
async def get_cached_value(
    key: str,
    m_type: Literal["document", "video", "image", "audio"],
    redis_client: Redis = Depends(get_redis_client),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    查詢指定檔案的處理進度（來自 Redis 快取）。

    - `m_type`：媒體類型，固定為 `document` / `video` / `image` / `audio` 之一
    - `key`：上傳時回傳的 `correlation_id`（即處理任務 ID）

    回傳該任務目前的處理狀態與結果（JSON 格式）；若任務尚未存在、已過期，或不屬於目前使用者則回傳 404。
    """
    # 使用 combine_key_ 函數組合完整的 key
    full_key = combine_key_(key, m_type)
    not_found = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Key '{full_key}' not found in cache",
    )

    value = await redis_client.get(full_key)
    if value is None:
        raise not_found

    # 嘗試將 value 解析為 JSON，如果解析成功則返回解析後的對象
    try:
        parsed_value = json.loads(value)
    except json.JSONDecodeError:
        # VIE01-429: a non-JSON value carries no verifiable owner -- treat it the
        # same as "not found" rather than returning it to whoever asks.
        raise not_found from None

    # VIE01-429: same ownership check as GET /cache/all -- a record without a
    # branch_id matching the caller is 404, not leaked to whoever guesses
    # another user's correlation id.
    if not isinstance(parsed_value, dict) or parsed_value.get("branch_id") != current_user["sub"]:
        raise not_found

    return {
        "key": full_key,
        "original_key": key,
        "m_type": m_type,
        "value": parsed_value  # 返回解析後的 JSON 對象
    }


# VIE01 / BF05-23 (VIE01-448): the four orchestrators (09/10/11/12) each ZADD
# their own jobs' keys into user_jobs_z:{branch_id} on every state write,
# scored by write time and trimmed to the job TTL -- same literal prefix,
# duplicated here since there's no shared import path across modules.
_USER_JOBS_INDEX_PREFIX = "user_jobs_z:"
# The SET the orchestrators wrote before BF05-23. Folded into the sorted set the
# first time its owner lists their jobs (migration fallback; the set is bounded
# by the job TTL). scripts/backfill_user_job_index.py covers keys no index has.
_LEGACY_USER_JOBS_KEY_PREFIX = "user_jobs:"
_CACHE_ALL_DEFAULT_LIMIT = 100
_CACHE_ALL_MAX_LIMIT = 500


def _parse_cursor(cursor: str | None) -> int:
    if cursor is None or cursor == "":
        return 0
    if not cursor.isdigit():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid cursor")
    return int(cursor)


async def _fold_legacy_index(redis_client: Redis, user_id: str, index_key: str) -> None:
    """Move a pre-BF05-23 user_jobs:{user} SET into the sorted-set index, once."""
    legacy_key = f"{_LEGACY_USER_JOBS_KEY_PREFIX}{user_id}"
    members = await redis_client.smembers(legacy_key)
    if not members:
        return
    now = time.time()
    await redis_client.zadd(index_key, dict.fromkeys(members, now), nx=True)
    await redis_client.delete(legacy_key)


@router.get(
    "/cache/all",
    tags=["Processing"],
    status_code=status.HTTP_200_OK,
    summary="查詢目前使用者所有檔案的處理進度",
    description=f"""
List the caller's own processing jobs, newest first, one bounded page at a time (BF05-23).

- `limit`: page size, 1-{_CACHE_ALL_MAX_LIMIT} (default {_CACHE_ALL_DEFAULT_LIMIT}).
- `cursor`: pass the previous response's `next_cursor` to get the next page; `next_cursor` is
  `null` on the last page. Treat it as opaque.

Reads only the caller's own job index -- never a scan of other users' keys -- and still returns
only entries whose `branch_id` matches the caller. `count` is the number of entries in this
page. A job that is updated while you page moves to the front, so it may appear twice or be
skipped once; re-list from the start for a consistent view.
""",
)
async def get_all_redis_cache(
    limit: int = Query(_CACHE_ALL_DEFAULT_LIMIT, ge=1, le=_CACHE_ALL_MAX_LIMIT),
    cursor: str | None = Query(None, description="next_cursor from the previous page"),
    redis_client: Redis = Depends(get_redis_client),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    查詢目前登入使用者上傳任務的處理進度（分頁，最新的在前）。

    透過使用者自己的 job 索引（sorted set，`ZREVRANGE`）分頁查詢，不會掃描其他使用者的 key；
    並仍過濾出 `branch_id` 與當前使用者相符的條目，不信任索引本身的歸屬。
    """
    user_id = current_user["sub"]
    offset = _parse_cursor(cursor)
    index_key = f"{_USER_JOBS_INDEX_PREFIX}{user_id}"
    cache_data: dict[str, Any] = {}

    try:
        if offset == 0:
            try:
                await _fold_legacy_index(redis_client, user_id, index_key)
            except RedisError as e:
                logger.warning(f"Failed to fold the legacy job index for {user_id}: {e}")

        # One extra entry tells us whether another page exists.
        keys = await redis_client.zrevrange(index_key, offset, offset + limit)
        has_more = len(keys) > limit
        keys = keys[:limit]
        if not keys:
            return {"count": 0, "data": cache_data, "next_cursor": None, "limit": limit}

        values = await redis_client.mget(*keys)
        stale_keys = []
        for key, raw in zip(keys, values):
            if raw is None:
                stale_keys.append(key)
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            # Never trust the index alone for ownership -- re-verify from the
            # record itself, same principle as the single-lookup endpoint above.
            if isinstance(parsed, dict) and parsed.get("branch_id") == user_id:
                cache_data[key] = parsed

        if stale_keys:
            try:
                await redis_client.zrem(index_key, *stale_keys)
            except RedisError as e:
                logger.debug(f"Failed to prune stale job index entries: {e}")

        # Pruned entries shift later ones forward; step back by that many so none is skipped.
        next_cursor = str(offset + limit - len(stale_keys)) if has_more else None
        return {"count": len(cache_data), "data": cache_data, "next_cursor": next_cursor, "limit": limit}

    except RedisError as e:
        logger.error("Failed to retrieve processing cache: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve processing cache",
        ) from e
