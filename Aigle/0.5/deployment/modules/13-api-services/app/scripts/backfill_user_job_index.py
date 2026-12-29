"""One-off migration for BF05-23 / VIE01-448: build the per-user job index from existing keys.

GET /processing/cache/all now pages each user's jobs from the sorted set user_jobs_z:{branch_id},
which the 09-12 orchestrators write on every state change. Jobs written before the upgrade are
only in the old user_jobs:{branch_id} SET (the endpoint folds that in on first use) or, if they
predate any index, in no index at all. This script finds both with SCAN -- never KEYS -- and adds
them to their owner's sorted set. It is the only place SCAN is used: the request path never
scans. Safe to re-run (ZADD NX never moves an entry the orchestrators already scored).

Run once after upgrading modules 09-13, inside the gateway container:
    docker exec raptor-api-gateway-$RAPTOR_VERSION python -m app.scripts.backfill_user_job_index --dry-run
    docker exec raptor-api-gateway-$RAPTOR_VERSION python -m app.scripts.backfill_user_job_index

Connection settings come from GATEWAY_REDIS_HOST / _PORT / _DB / _PASSWORD, like the gateway.
Un-indexed job keys also expire on their own with the orchestrators' TTL (24 h by default).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator

import redis

MEDIA_TYPES = ("document", "video", "image", "audio")
INDEX_PREFIX = "user_jobs_z:"
LEGACY_PREFIX = "user_jobs:"
DEFAULT_JOB_TTL_S = 86400  # the orchestrators' REDIS_KEY_TTL


def _batches(it: Iterator[str], size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for item in it:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def backfill(client: redis.Redis, *, job_ttl_s: int = DEFAULT_JOB_TTL_S, scan_count: int = 500,
             dry_run: bool = False, now: float | None = None) -> dict[str, int]:
    """Index every job key under its owner. Returns counts for the summary line."""
    now = time.time() if now is None else now
    stats = {"scanned": 0, "indexed": 0, "skipped_no_owner": 0, "legacy_sets_folded": 0}
    owners: set[str] = set()

    for m_type in MEDIA_TYPES:
        keys = client.scan_iter(match=f"{m_type}_orchestrator:*", count=scan_count)
        for batch in _batches(keys, scan_count):
            stats["scanned"] += len(batch)
            pipe = client.pipeline(transaction=False)
            for key in batch:
                pipe.get(key)
                pipe.pttl(key)
            replies = pipe.execute()
            candidates = []
            for key, raw, pttl in zip(batch, replies[0::2], replies[1::2]):
                try:
                    branch_id = json.loads(raw).get("branch_id") if raw else None
                except (json.JSONDecodeError, AttributeError):
                    branch_id = None
                if not branch_id:
                    stats["skipped_no_owner"] += 1
                    continue
                candidates.append((key, branch_id, pttl))

            # ZADD NX is a no-op on a key already in its owner's index (re-run safety), so check
            # membership first -- otherwise "indexed" overcounts every already-indexed key on
            # every re-run, including --dry-run, which never gets to see ZADD's own return value.
            scores_pipe = client.pipeline(transaction=False)
            for key, branch_id, _ in candidates:
                scores_pipe.zscore(f"{INDEX_PREFIX}{branch_id}", key)
            existing_scores = scores_pipe.execute() if candidates else []

            writes = client.pipeline(transaction=False)
            for (key, branch_id, pttl), existing in zip(candidates, existing_scores):
                if existing is not None:
                    continue
                # Approximate the last write from the remaining TTL (orchestrators SETEX with
                # job_ttl_s on every write), so backfilled jobs sort roughly where they belong.
                remaining = pttl / 1000 if pttl and pttl > 0 else job_ttl_s
                score = now - max(0.0, job_ttl_s - remaining)
                index_key = f"{INDEX_PREFIX}{branch_id}"
                writes.zadd(index_key, {key: score}, nx=True)
                writes.expire(index_key, job_ttl_s)
                owners.add(branch_id)
                stats["indexed"] += 1
            if not dry_run:
                writes.execute()

    # Old per-user SETs: fold the rest in (entries whose job key is gone are pruned on read).
    for legacy_key in client.scan_iter(match=f"{LEGACY_PREFIX}*", count=scan_count):
        if client.type(legacy_key) != "set":
            continue
        branch_id = legacy_key[len(LEGACY_PREFIX):]
        members = client.smembers(legacy_key)
        if not dry_run:
            pipe = client.pipeline(transaction=True)
            if members:
                pipe.zadd(f"{INDEX_PREFIX}{branch_id}", dict.fromkeys(members, now), nx=True)
                pipe.expire(f"{INDEX_PREFIX}{branch_id}", job_ttl_s)
            pipe.delete(legacy_key)
            pipe.execute()
        stats["legacy_sets_folded"] += 1

    stats["owners"] = len(owners)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="count what would be indexed, write nothing")
    parser.add_argument("--job-ttl", type=int, default=DEFAULT_JOB_TTL_S,
                        help="the orchestrators' REDIS_KEY_TTL in seconds (default 86400)")
    parser.add_argument("--scan-count", type=int, default=500, help="SCAN COUNT hint and batch size")
    args = parser.parse_args(argv)

    client = redis.Redis(
        host=os.getenv("GATEWAY_REDIS_HOST", "raptor-redis-standalone"),
        port=int(os.getenv("GATEWAY_REDIS_PORT", "6379")),
        db=int(os.getenv("GATEWAY_REDIS_DB", "0")),
        password=os.getenv("GATEWAY_REDIS_PASSWORD") or None,
        decode_responses=True,
    )
    stats = backfill(client, job_ttl_s=args.job_ttl, scan_count=args.scan_count, dry_run=args.dry_run)
    prefix = "[dry run] would index" if args.dry_run else "indexed"
    print(f"{prefix} {stats['indexed']} of {stats['scanned']} job keys for {stats['owners']} users; "
          f"{stats['skipped_no_owner']} without an owner skipped; "
          f"{stats['legacy_sets_folded']} legacy user_jobs sets folded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
