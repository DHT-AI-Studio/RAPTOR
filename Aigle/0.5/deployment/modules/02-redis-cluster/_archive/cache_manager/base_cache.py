import json
import logging
from typing import Any

from redis import ConnectionPool as SyncConnectionPool
from redis import Redis
from redis.asyncio import ConnectionPool as AsyncConnectionPool
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio import RedisCluster as AsyncRedisCluster
from redis.cluster import RedisCluster

logger = logging.getLogger(__name__)


def _dumps(value: Any) -> bytes:
    """Serialize a cache value as JSON (BF05-27 / 27-4: this used to be pickle).

    Only JSON-compatible values (None, bool, int, float, str, list, dict with str keys) can be
    cached. Anything else raises TypeError instead of being stored in a format that executes
    code when it is read back."""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"cache values must be JSON-serializable, got {type(value).__name__}: {exc}") from exc


def _loads(raw: bytes | str | None) -> Any | None:
    """Read a cached value. A missing key, or bytes that are not valid JSON (for example an entry
    written by the old pickle format, or tampered with), is a cache miss: nothing is ever
    unpickled or executed."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        logger.warning("cache entry is not valid JSON (old pickle format or corrupted): treated as a miss")
        return None


class BaseCache:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        max_connections: int = 100,
        ttl: int = 3600,
        is_cluster: bool = False,
        **kwargs
    ):
        self.ttl = ttl
        self.is_cluster = is_cluster
        self._closed = False
        
        pool_kwargs = {
            "max_connections": max_connections,
        }

        if is_cluster:
            self.sync_client = RedisCluster.from_url(
                f"redis://{host}:{port}", 
                password=password, 
                **pool_kwargs
            )
            self.async_client = AsyncRedisCluster.from_url(
                f"redis://{host}:{port}", 
                password=password, 
                **pool_kwargs
            )
        else:
            self.sync_client = Redis(
                connection_pool=SyncConnectionPool.from_url(
                    f"redis://{host}:{port}/{db}", 
                    password=password, 
                    **pool_kwargs
                )
            )
            self.async_client = AsyncRedis(
                connection_pool=AsyncConnectionPool.from_url(
                    f"redis://{host}:{port}/{db}", 
                    password=password, 
                    **pool_kwargs
                )
            )

    def close(self):
        """Close sync connections and schedule async cleanup"""
        if self._closed:
            return
        self._closed = True

        try:
            if hasattr(self.sync_client, 'close'):
                self.sync_client.close()
        except Exception:
            pass

    async def aclose(self):
        if self._closed:
            return
        self._closed = True
        try:
            if hasattr(self.async_client, 'aclose'):
                await self.async_client.aclose()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.aclose()

    def get(self, key: str) -> Any | None:
        value = self.sync_client.get(key)
        return _loads(value)

    def set(self, key: str, value: Any, ttl: int | None = None, **kwargs) -> None:
        if ttl is None:
            ttl = self.ttl
        self.sync_client.setex(key, ttl, _dumps(value))

    def delete(self, key: str) -> None:
        self.sync_client.delete(key)

    async def aget(self, key: str) -> Any | None:
        value = await self.async_client.get(key)
        return _loads(value)

    async def aset(self, key: str, value: Any, ttl: int | None = None, **kwargs) -> None:
        if ttl is None:
            ttl = self.ttl
        await self.async_client.setex(key, ttl, _dumps(value))

    async def adelete(self, key: str) -> None:
        await self.async_client.delete(key)

    def mget(self, keys: list[str]) -> list[Any | None]:
        values = self.sync_client.mget(keys)
        return [_loads(v) for v in values]

    def mset(self, items: dict[str, Any], ttl: int | None = None) -> None:
        if ttl is None:
            ttl = self.ttl
        pipeline = self.sync_client.pipeline()
        for key, value in items.items():
            pipeline.setex(key, ttl, _dumps(value))
        pipeline.execute()

    async def amget(self, keys: list[str]) -> list[Any | None]:
        values = await self.async_client.mget(keys)
        return [_loads(v) for v in values]

    async def amset(self, items: dict[str, Any], ttl: int | None = None) -> None:
        if ttl is None:
            ttl = self.ttl
        async with self.async_client.pipeline() as pipeline:
            for key, value in items.items():
                pipeline.setex(key, ttl, _dumps(value))
            await pipeline.execute()

    def clear_by_pattern(self, pattern: str):
        """Delete keys matching the given pattern (sync)"""
        pipeline = self.sync_client.pipeline()
        count = 0
        for key in self.sync_client.scan_iter(match=pattern):
            pipeline.delete(key)
            count += 1
            if count % 100 == 0:
                pipeline.execute()
        if count % 100 != 0:
            pipeline.execute()

    async def aclear_by_pattern(self, pattern: str):
        """Delete keys matching the given pattern (async)"""
        count = 0
        pipeline = self.async_client.pipeline()
        async for key in self.async_client.scan_iter(match=pattern):
            pipeline.delete(key)
            count += 1
            if count % 100 == 0:
                await pipeline.execute()
        if count % 100 != 0:
            await pipeline.execute()

    def exists(self, key: str) -> bool:
        """Check if a key exists in Redis (sync)"""
        return self.sync_client.exists(key)

    async def aexists(self, key: str) -> bool:
        """Check if a key exists in Redis (async)"""
        return await self.async_client.exists(key)