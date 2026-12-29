"""CM-5 / VIE01-408: consumes Module 23's moderation.flagged Kafka topic (fired
on flag creation and on every status transition -- see 23's moderation_flags.py)
and keeps Chunk/Source.review_status in sync, so search can exclude flagged
content by default without calling Module 23 per result (searcher.py's
_filters()/_source_filters()).

Every event carries the flag's *current* status; there is no separate
"created" vs "updated" event type, so applying one is always just: set
review_status to event["status"], idempotently. asset_path + version_id are
always present on every event (CM-5's ModerationFlagCreate/Record require
both, on every flag, regardless of content type -- so an admin reviewing one
can always see the real asset, not just an opaque id), but chunk_id/moment_id
-- an optional finer-grained sub-reference, at most one of the two -- take
priority here when present, since they name the exact piece of content that
was actually flagged, not just the asset it belongs to:

  * chunk_id or moment_id -> Chunk.chunk_id = that value. moment_id is already
    the exact chunk_id Module 11's video moments get in this database (same
    hash as kafka_consumer._stable_chunk_id(); see that module's own
    kafka_handler.py comment on _report_moment_flags()).
  * neither set (the flag is about the whole asset, e.g. an image) ->
    Source (asset_path, version_id).

Deliberately simpler than kafka_consumer.run_consumer()'s DLQ-based retry: a
stuck review_status sync is a degraded search filter, not a lost upload, so
after giving up this logs loudly and moves on (commits) rather than leaving
the partition stalled -- the next event for the same content (if any) still
corrects it, and nothing here is the only copy of anything.

GB-6: a flag is reported (CM-2/CM-3, or GB-6's own whole-summary flag) as soon
as its own moderation verdict is known, which is well before the indexer
writes the Chunk/Source it refers to -- the two ran in different services at
different pipeline stages even before GB-6 (indexing is one of the last
steps; flagging happens near the start). _apply()'s UPDATE then matches zero
rows: ArcadeDB reports this as a normal 0-row result, not an error, so the
old code treated it as success and silently never actually synced anything
the first time around. _RowNotYetIndexed below makes that case retryable
(moderation_flag_wait_attempts, with a real sleep between attempts -- unlike
the genuine-error path, this is an expected eventual-consistency wait, not a
transient failure) instead of a silent no-op.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from aiokafka import AIOKafkaConsumer
from raptor_tracing import consume

from app.core.config import settings
from app.services.arcadedb_client import ArcadeDBClient, db_name_for

logger = logging.getLogger("personal_db.moderation_flag_consumer")


class _RowNotYetIndexed(Exception):
    """Zero rows matched -- the Chunk/Source isn't written yet. Retryable, unlike a genuine ArcadeDB/network error."""


async def _apply(client: ArcadeDBClient, event: dict[str, Any]) -> None:
    branch_id = event.get("branch_id")
    status = event.get("status")
    if not branch_id or not status:
        logger.warning("[moderation-flag-consumer] event missing branch_id/status, skipping: %s", event)
        return

    db = db_name_for(branch_id)
    if not await client.database_exists(db):
        logger.warning("[moderation-flag-consumer] database for branch %s not initialized, skipping", branch_id)
        return

    chunk_id = event.get("chunk_id") or event.get("moment_id")
    asset_path = event.get("asset_path")
    if chunk_id:
        result = await client.command(
            db, "UPDATE Chunk SET review_status = :s WHERE chunk_id = :c",
            params={"s": status, "c": chunk_id},
        )
        content_desc = f"chunk_id={chunk_id}"
    elif asset_path:
        version_id = event.get("version_id")
        if not version_id:
            logger.warning("[moderation-flag-consumer] asset_path %r has no version_id, skipping", asset_path)
            return
        result = await client.command(
            db, "UPDATE Source SET review_status = :s WHERE asset_path = :a AND version_id = :v",
            params={"s": status, "a": asset_path, "v": version_id},
        )
        content_desc = f"asset_path={asset_path!r} version_id={version_id}"
    else:
        logger.warning("[moderation-flag-consumer] event has no content reference, skipping: %s", event)
        return

    updated = result[0].get("count", 0) if result else 0
    if not updated:
        raise _RowNotYetIndexed(content_desc)


async def run_moderation_flag_consumer(client: ArcadeDBClient) -> None:
    """Subscribe to moderation.flagged and apply events indefinitely. Designed
    to run as a background asyncio.Task alongside run_consumer(); responds to
    asyncio.CancelledError for clean shutdown."""
    consumer = AIOKafkaConsumer(
        settings.moderation_flag_topic,
        bootstrap_servers=settings.kafka_bootstrap,
        group_id=settings.moderation_flag_group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda v: json.loads(v.decode()),
    )
    await consumer.start()
    logger.info("[moderation-flag-consumer] started -- topic=%s group=%s",
                settings.moderation_flag_topic, settings.moderation_flag_group_id)
    try:
        async for msg in consumer:
            applied = False
            not_yet_indexed = False  # only this -- not a generic failure -- is worth the extended wait below
            for attempt in range(1, settings.kafka_max_attempts + 1):
                try:
                    await consume(msg, _apply(client, msg.value))
                    applied = True
                    break
                except asyncio.CancelledError:
                    raise
                except _RowNotYetIndexed as exc:
                    logger.info("[moderation-flag-consumer] %s not indexed yet (attempt %d/%d), waiting: %s",
                                exc, attempt, settings.kafka_max_attempts, msg.value)
                    not_yet_indexed = True
                    break  # not a transient error -- drop into the wait loop below instead of retrying immediately
                except Exception as exc:  # noqa: BLE001 -- retry loop logs each attempt, eventually gives up and moves on
                    not_yet_indexed = False
                    logger.error("[moderation-flag-consumer] attempt %d/%d failed for %s: %s",
                                 attempt, settings.kafka_max_attempts, msg.value, exc)

            if not applied and not_yet_indexed:
                for wait_attempt in range(1, settings.moderation_flag_wait_attempts + 1):
                    await asyncio.sleep(settings.moderation_flag_wait_interval_seconds)
                    try:
                        await _apply(client, msg.value)
                        applied = True
                        break
                    except asyncio.CancelledError:
                        raise
                    except _RowNotYetIndexed:
                        continue
                    except Exception as exc:  # noqa: BLE001 -- same give-up-and-move-on philosophy as the loop above
                        logger.error("[moderation-flag-consumer] wait-attempt %d/%d failed for %s: %s",
                                     wait_attempt, settings.moderation_flag_wait_attempts, msg.value, exc)

            if not applied:
                logger.warning(
                    "[moderation-flag-consumer] giving up after %d initial attempts%s -- "
                    "review_status was never applied for %s, search filter stays degraded for this content "
                    "until the next flag event (if any) corrects it",
                    settings.kafka_max_attempts,
                    f" + {settings.moderation_flag_wait_attempts} wait attempts "
                    f"({settings.moderation_flag_wait_attempts * settings.moderation_flag_wait_interval_seconds:.0f}s)"
                    if not_yet_indexed else "",
                    msg.value,
                )
            await consumer.commit()
    finally:
        await consumer.stop()
        logger.info("[moderation-flag-consumer] stopped")
