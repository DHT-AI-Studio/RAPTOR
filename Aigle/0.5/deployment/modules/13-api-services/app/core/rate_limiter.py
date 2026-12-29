# app/core/rate_limiter.py
"""Redis rate limiters: per-user sliding-window request limits (all routes, plus a GPU-route budget),
failed logins per IP and per username, and hourly quotas."""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import math
import secrets
import time
from collections.abc import Iterable

from fastapi import HTTPException, status
from prometheus_client import Counter
from redis.asyncio import Redis
from redis.exceptions import RedisError

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-user request limits (BF05-23 / VIE01-448)
# ---------------------------------------------------------------------------
# A real sliding window (a "sliding log"): one sorted set per user and scope, holding a
# timestamped member for each request counted in the last `window_s` seconds. Unlike the old
# fixed minute bucket there is no 2x burst at a minute boundary, and Retry-After is the exact
# time until the oldest counted request leaves the window. Memory is at most limit + 1 members
# per key, and the key expires one second after the window once the user goes quiet.
#
# Key pattern:  ratelimit:sw:{scope}:{user_id}   (scope: "api" for every route, "gpu" for
# GPU-backed routes -- see is_gpu_route). A new prefix, so it can never collide with the old
# rate_limit:{user}:{minute} string counters, which expire on their own.
_SW_KEY_TPL = "ratelimit:sw:{scope}:{key}"

# Redis outages, by scope and what the limiter did (allowed = failed open, refused = failed
# closed with 503). Low-cardinality labels only.
RATE_LIMIT_REDIS_ERRORS = Counter(
    "gateway_rate_limit_redis_errors_total",
    "Rate-limit checks that could not reach Redis, by scope and outcome (allowed, refused).",
    ["scope", "outcome"],
)

# Retry-After on a 503 while the limiter's Redis is unreachable.
UNAVAILABLE_RETRY_AFTER_S = 5


async def check_rate_limit(
    redis: Redis,
    api_key: str,
    limit_per_minute: int,
    *,
    scope: str = "api",
    window_s: int = 60,
    fail_closed: bool = False,
) -> None:
    """Count one request for `api_key` in `scope`; raise 429 once over `limit_per_minute`
    within any rolling `window_s`-second window.

    A rejected request is not counted, so a client that waits for Retry-After gets through.
    A limit of 0 is off.

    Redis outage (an explicit choice per scope, BF05-23): with `fail_closed` the request is
    refused with 503 rate_limiter_unavailable; otherwise it is allowed. Either way it is logged
    at WARNING and counted in gateway_rate_limit_redis_errors_total.
    """
    if limit_per_minute <= 0:
        return
    key = _SW_KEY_TPL.format(scope=scope, key=api_key)
    window_ms = window_s * 1000
    now_ms = int(time.time() * 1000)
    member = f"{now_ms}-{secrets.token_hex(4)}"

    try:
        pipe = redis.pipeline(transaction=True)
        pipe.zremrangebyscore(key, 0, now_ms - window_ms)
        pipe.zadd(key, {member: now_ms})
        pipe.zcard(key)
        pipe.pexpire(key, window_ms + 1000)
        count = (await pipe.execute())[2]

        if count <= limit_per_minute:
            return

        # Over the limit: un-count this request, then find the request that has to leave the
        # window before one more fits -- the (count - limit)-th oldest of the others.
        pipe = redis.pipeline(transaction=True)
        pipe.zrem(key, member)
        pipe.zrange(key, count - 1 - limit_per_minute, count - 1 - limit_per_minute, withscores=True)
        _, oldest = await pipe.execute()
    except RedisError as exc:
        if fail_closed:
            RATE_LIMIT_REDIS_ERRORS.labels(scope=scope, outcome="refused").inc()
            _logger.warning("Rate limiter (%s) Redis error: %s -- refusing request (fail closed)", scope, exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error": "rate_limiter_unavailable", "scope": scope},
                headers={"Retry-After": str(UNAVAILABLE_RETRY_AFTER_S)},
            ) from exc
        RATE_LIMIT_REDIS_ERRORS.labels(scope=scope, outcome="allowed").inc()
        _logger.warning("Rate limiter (%s) Redis error: %s -- allowing request (fail open)", scope, exc)
        return

    oldest_ms = oldest[0][1] if oldest else now_ms
    retry_after = max(1, math.ceil((oldest_ms + window_ms - now_ms) / 1000))
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail={
            "error": "rate_limit_exceeded",
            "scope": scope,
            "limit_per_minute": limit_per_minute,
            "current_count": count - 1,
        },
        headers={"Retry-After": str(retry_after)},
    )


def is_gpu_route(method: str, path: str, api_version: str, patterns: Iterable[str]) -> bool:
    """True when `METHOD path` matches one of `patterns` ("POST /inference/*", ...).

    Patterns are relative to /api/{api_version} and use fnmatch globs (`*` also spans `/`).
    """
    prefix = f"/api/{api_version}"
    if path.startswith(prefix + "/"):
        path = path[len(prefix):]
    target = f"{method.upper()} {path.rstrip('/') or '/'}"
    return any(fnmatch.fnmatchcase(target, pattern) for pattern in patterns)


# ---------------------------------------------------------------------------
# Failed-login limits for /sso/login (BF05-3 / VIE01-428)
# ---------------------------------------------------------------------------
# Key pattern:  login_fail:{scope}:{id}:{minute_bucket}
# `scope` is "ip" or "user"; usernames are hashed so Redis holds no raw names.
_LOGIN_KEY_TPL = "login_fail:{scope}:{id}:{bucket}"


def _login_keys(ip: str, username: str, bucket: int) -> tuple[str, str]:
    user_hash = hashlib.sha256(username.strip().lower().encode()).hexdigest()
    return (
        _LOGIN_KEY_TPL.format(scope="ip", id=ip, bucket=bucket),
        _LOGIN_KEY_TPL.format(scope="user", id=user_hash, bucket=bucket),
    )


async def check_login_failures(
    redis: Redis, ip: str, username: str, ip_limit: int, user_limit: int,
) -> None:
    """Raise 429 when this IP or username already has too many failed logins this minute.

    A fixed one-minute window (documented choice for login failures: Retry-After is exact, the
    end of the current minute). A limit of 0 is off. Fails open when Redis is unreachable, by
    design: a Redis outage must not lock every user out of signing in.
    """
    now = time.time()
    bucket = math.floor(now / 60)
    ip_key, user_key = _login_keys(ip, username, bucket)
    try:
        ip_count, user_count = await redis.mget(ip_key, user_key)
    except RedisError as exc:
        _logger.warning(f"Login limiter Redis error: {exc} — allowing request")
        return

    if (ip_limit and int(ip_count or 0) >= ip_limit) or (user_limit and int(user_count or 0) >= user_limit):
        retry_after = max(1, math.ceil((bucket + 1) * 60 - now))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )


async def record_login_failure(redis: Redis, ip: str, username: str) -> None:
    """Count one failed login against both the IP and the username."""
    ip_key, user_key = _login_keys(ip, username, math.floor(time.time() / 60))
    try:
        pipe = redis.pipeline()
        for key in (ip_key, user_key):
            pipe.incr(key)
            pipe.expire(key, 90)
        await pipe.execute()
    except RedisError as exc:
        _logger.warning(f"Login limiter Redis error: {exc} — failure not counted")


# ---------------------------------------------------------------------------
# Hourly per-user quotas for heavy admin actions (BF05-7 / VIE01-432)
# ---------------------------------------------------------------------------
# Key pattern:  quota:{scope}:{user_id}:{hour_bucket}
_QUOTA_KEY_TPL = "quota:{scope}:{id}:{bucket}"


async def check_hourly_quota(redis: Redis, scope: str, user_id: str, limit_per_hour: int) -> None:
    """Count one `scope` action for `user_id` this hour; raise 429 once over `limit_per_hour`.

    A fixed one-hour window (documented choice: Retry-After is exact, the end of the current
    hour). A limit of 0 is off. Fails open when Redis is unreachable, by design: these actions
    are model-admin only and already behind the per-user request limits.
    """
    if limit_per_hour <= 0:
        return
    now = time.time()
    bucket = math.floor(now / 3600)
    key = _QUOTA_KEY_TPL.format(scope=scope, id=user_id, bucket=bucket)
    try:
        pipe = redis.pipeline()
        pipe.incr(key)
        pipe.expire(key, 3700)
        count = (await pipe.execute())[0]
    except RedisError as exc:
        _logger.warning(f"Quota limiter Redis error: {exc} — allowing request")
        return

    if count > limit_per_hour:
        retry_after = max(1, math.ceil((bucket + 1) * 3600 - now))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"error": "quota_exceeded", "scope": scope, "limit_per_hour": limit_per_hour},
            headers={"Retry-After": str(retry_after)},
        )
