# services/document_orchestrator_service/redis_manager.py

import json
import logging
import os
import time
from typing import Any

import redis
from config import (
    #REDIS_HOST,
    #REDIS_PORT,
    REDIS_DB,
    REDIS_KEY_PREFIX,
    REDIS_KEY_TTL,
)
from dotenv import load_dotenv

# 計算上層資料夾的路徑
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 構建 .env 檔案的完整路徑
dotenv_path = os.path.join(parent_dir, ".env")

# 載入上層資料夾的 .env 檔案
load_dotenv(dotenv_path)
REDIS_HOST = os.getenv("REDIS_HOST",)
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_PORT = int(os.getenv("REDIS_PORT"))
logger = logging.getLogger(__name__)

# VIE01 / BF05-23 (VIE01-448): GET /processing/cache/all (module 13) reads each
# caller's own jobs from this per-owner index instead of scanning every user's
# keys. set_state() below ZADDs the job's key into a sorted set scored by the
# write time, so module 13 can page it newest-first with a bounded ZREVRANGE.
# Entries older than the job TTL are trimmed on every write (the job key itself
# expires key_ttl after its last write), so the index stays bounded. Same key
# name is duplicated in module 13's processing.py -- no shared import path.
# The old user_jobs:{branch_id} SET is no longer written; module 13 folds any
# leftover one into this index once.
USER_JOBS_INDEX_PREFIX = "user_jobs_z:"

class RedisStateManager:
    def __init__(self):
        self.client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            password=REDIS_PASSWORD or None,
            db=REDIS_DB,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_keepalive=True,
            health_check_interval=30
        )
        self.key_prefix = REDIS_KEY_PREFIX
        self.key_ttl = REDIS_KEY_TTL
        
        # 測試連接
        try:
            self.client.ping()
            logger.info(f"Redis connected successfully at {REDIS_HOST}:{REDIS_PORT}")
        except redis.RedisError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    def _make_key(self, correlation_id: str) -> str:
        """生成 Redis key"""
        return f"{self.key_prefix}{correlation_id}"
    
    def set_state(self, correlation_id: str, state: dict[str, Any]) -> bool:
        """設置處理狀態"""
        try:
            key = self._make_key(correlation_id)
            # 將 state 序列化為 JSON
            value = json.dumps(state, ensure_ascii=False, default=str)
            self.client.setex(key, self.key_ttl, value)
            self._index_for_owner(key, state.get("branch_id"))
            logger.debug(f"State saved to Redis: {correlation_id}")
            return True
        except (redis.RedisError, TypeError, ValueError) as e:
            logger.error(f"Failed to set state in Redis: {e}")
            return False

    def _index_for_owner(self, key: str, branch_id: str | None) -> None:
        """Best-effort: adds `key` to its owner's job index. Never fails set_state --
        losing this index just means that one job falls back to not showing up in
        GET /cache/all (the job's own record is unaffected)."""
        if not branch_id:
            return
        try:
            index_key = f"{USER_JOBS_INDEX_PREFIX}{branch_id}"
            now = time.time()
            pipe = self.client.pipeline(transaction=False)
            pipe.zadd(index_key, {key: now})
            pipe.zremrangebyscore(index_key, "-inf", now - self.key_ttl)
            pipe.expire(index_key, self.key_ttl)
            pipe.execute()
        except Exception as e:  # noqa: BLE001 -- best-effort side index, must never fail set_state itself
            logger.warning(f"Failed to index {key} for owner {branch_id}: {e}")

    def get_state(self, correlation_id: str) -> dict[str, Any] | None:
        """獲取處理狀態"""
        try:
            key = self._make_key(correlation_id)
            value = self.client.get(key)
            if value:
                state = json.loads(value)
                logger.debug(f"State retrieved from Redis: {correlation_id}")
                return state
            return None
        except (redis.RedisError, ValueError, TypeError) as e:
            logger.error(f"Failed to get state from Redis: {e}")
            return None
    
    def update_state(self, correlation_id: str, updates: dict[str, Any]) -> bool:
        """更新處理狀態"""
        try:
            state = self.get_state(correlation_id)
            if state is None:
                logger.warning(f"State not found for update: {correlation_id}")
                return False
            
            # 更新狀態
            state.update(updates)
            return self.set_state(correlation_id, state)
        except (TypeError, AttributeError) as e:
            logger.error(f"Failed to update state in Redis: {e}")
            return False
    
    def delete_state(self, correlation_id: str) -> bool:
        """刪除處理狀態"""
        try:
            key = self._make_key(correlation_id)
            self.client.delete(key)
            logger.debug(f"State deleted from Redis: {correlation_id}")
            return True
        except redis.RedisError as e:
            logger.error(f"Failed to delete state from Redis: {e}")
            return False
    
    def extend_ttl(self, correlation_id: str, ttl: int | None = None) -> bool:
        """延長 TTL"""
        try:
            key = self._make_key(correlation_id)
            ttl = ttl or self.key_ttl
            self.client.expire(key, ttl)
            return True
        except redis.RedisError as e:
            logger.error(f"Failed to extend TTL in Redis: {e}")
            return False
    
    def close(self):
        """關閉 Redis 連接"""
        try:
            self.client.close()
            logger.info("Redis connection closed")
        except redis.RedisError as e:
            logger.error(f"Error closing Redis connection: {e}")
