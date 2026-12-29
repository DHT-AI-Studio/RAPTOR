"""CM-5 / VIE01-408: unit tests for moderation_flag_consumer._apply() -- keeps
Chunk/Source.review_status in sync with Module 23's moderation.flagged events.

Same FakeClient style as test_graph_search.py: no live ArcadeDB, routes by call.

GB-6: _apply() now raises _RowNotYetIndexed when the UPDATE matches zero rows
(the flag's own Chunk/Source hasn't been written by the indexer yet -- a real,
previously-live race). FakeClient defaults to simulating a successful update
(count=1) so the tests below -- about SQL/params routing, not that race --
are unaffected; pass update_count=0 to simulate the race. The bottom of this
file covers run_moderation_flag_consumer()'s retry/backoff loop that
_RowNotYetIndexed feeds into.
"""
from __future__ import annotations

import app.services.moderation_flag_consumer as mfc
import pytest
from app.services.moderation_flag_consumer import _apply, _RowNotYetIndexed


class FakeClient:
    def __init__(self, db_exists: bool = True, update_count: int = 1):
        self._db_exists = db_exists
        self._update_count = update_count
        self.commands: list[tuple[str, dict]] = []

    async def database_exists(self, db):
        return self._db_exists

    async def command(self, db, sql, params=None, ignore_exists=False):
        self.commands.append((sql, params))
        return [{"count": self._update_count}]


def _event(**overrides) -> dict:
    return {"branch_id": "b1", "status": "flagged", "chunk_id": "c1", **overrides}


@pytest.mark.asyncio
async def test_chunk_id_updates_chunk_by_chunk_id():
    client = FakeClient()
    await _apply(client, _event(chunk_id="c1", asset_path=None, moment_id=None))

    assert len(client.commands) == 1
    sql, params = client.commands[0]
    assert "UPDATE Chunk" in sql and "chunk_id = :c" in sql
    assert params == {"s": "flagged", "c": "c1"}


@pytest.mark.asyncio
async def test_moment_id_updates_chunk_too_same_as_chunk_id():
    """A video moment's moment_id IS its Chunk.chunk_id in this database
    (same hash Module 11 derives) -- no separate "Moment" type exists."""
    client = FakeClient()
    await _apply(client, _event(chunk_id=None, moment_id="abc123", asset_path=None))

    sql, params = client.commands[0]
    assert "UPDATE Chunk" in sql and params == {"s": "flagged", "c": "abc123"}


@pytest.mark.asyncio
async def test_asset_path_updates_source_by_asset_path_and_version_id():
    client = FakeClient()
    await _apply(client, _event(chunk_id=None, moment_id=None, asset_path="assets/a.jpg", version_id="v1"))

    sql, params = client.commands[0]
    assert "UPDATE Source" in sql and "asset_path = :a" in sql and "version_id = :v" in sql
    assert params == {"s": "flagged", "a": "assets/a.jpg", "v": "v1"}


@pytest.mark.asyncio
async def test_status_transition_is_applied_the_same_way_as_creation():
    client = FakeClient()
    await _apply(client, _event(status="cleared"))

    assert client.commands[0][1]["s"] == "cleared"


@pytest.mark.parametrize("missing", ["branch_id", "status"])
@pytest.mark.asyncio
async def test_missing_branch_id_or_status_is_skipped(missing):
    client = FakeClient()
    event = _event()
    del event[missing]
    await _apply(client, event)

    assert client.commands == []


@pytest.mark.asyncio
async def test_uninitialized_database_is_skipped():
    client = FakeClient(db_exists=False)
    await _apply(client, _event())

    assert client.commands == []


@pytest.mark.asyncio
async def test_no_content_reference_is_skipped():
    client = FakeClient()
    await _apply(client, _event(chunk_id=None, moment_id=None, asset_path=None))

    assert client.commands == []


@pytest.mark.asyncio
async def test_asset_path_with_no_version_id_is_skipped():
    client = FakeClient()
    await _apply(client, _event(chunk_id=None, moment_id=None, asset_path="assets/a.jpg"))

    assert client.commands == []


# ----- GB-6: the UPDATE ran, but matched nothing yet -----

@pytest.mark.asyncio
async def test_zero_rows_matched_raises_row_not_yet_indexed_for_chunk():
    client = FakeClient(update_count=0)
    with pytest.raises(_RowNotYetIndexed):
        await _apply(client, _event(chunk_id="c1", asset_path=None, moment_id=None))
    assert len(client.commands) == 1  # the UPDATE still ran -- this isn't a skip


@pytest.mark.asyncio
async def test_zero_rows_matched_raises_row_not_yet_indexed_for_source():
    client = FakeClient(update_count=0)
    with pytest.raises(_RowNotYetIndexed):
        await _apply(client, _event(chunk_id=None, moment_id=None, asset_path="assets/a.jpg", version_id="v1"))
    assert len(client.commands) == 1


@pytest.mark.asyncio
async def test_one_row_matched_does_not_raise():
    client = FakeClient(update_count=1)
    await _apply(client, _event(chunk_id="c1", asset_path=None, moment_id=None))  # must not raise


# ----- GB-6: run_moderation_flag_consumer()'s retry/backoff loop -----

class _FakeMsg:
    def __init__(self, value):
        self.value = value


class _FakeAIOKafkaConsumer:
    """One instance per run_moderation_flag_consumer() call; always yields
    exactly one message then stops iterating (the real consumer's `async for`
    would otherwise run forever)."""
    last_instance: _FakeAIOKafkaConsumer | None = None

    def __init__(self, *args, **kwargs):
        self.commits = 0
        type(self).last_instance = self

    async def start(self):
        pass

    async def stop(self):
        pass

    async def commit(self):
        self.commits += 1

    def __aiter__(self):
        async def gen():
            yield _FakeMsg({"dummy": True})
        return gen()


@pytest.mark.asyncio
async def test_row_not_yet_indexed_retries_with_backoff_then_succeeds(monkeypatch):
    monkeypatch.setattr(mfc, "AIOKafkaConsumer", _FakeAIOKafkaConsumer)
    monkeypatch.setattr(mfc.settings, "kafka_max_attempts", 1)
    monkeypatch.setattr(mfc.settings, "moderation_flag_wait_attempts", 5)
    monkeypatch.setattr(mfc.settings, "moderation_flag_wait_interval_seconds", 0)

    sleeps: list[float] = []

    async def _fast_sleep(secs):
        sleeps.append(secs)

    monkeypatch.setattr(mfc.asyncio, "sleep", _fast_sleep)

    calls = {"n": 0}

    async def _fake_apply(client, event):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _RowNotYetIndexed("not yet")

    monkeypatch.setattr(mfc, "_apply", _fake_apply)

    await mfc.run_moderation_flag_consumer(client=object())

    assert calls["n"] == 3        # 1 initial attempt + 2 wait-loop attempts before success
    assert len(sleeps) == 2        # slept once before each wait-loop attempt
    assert _FakeAIOKafkaConsumer.last_instance.commits == 1  # still committed once resolved


@pytest.mark.asyncio
async def test_exhausting_wait_attempts_logs_a_loud_warning_but_still_commits(monkeypatch, caplog):
    monkeypatch.setattr(mfc, "AIOKafkaConsumer", _FakeAIOKafkaConsumer)
    monkeypatch.setattr(mfc.settings, "kafka_max_attempts", 1)
    monkeypatch.setattr(mfc.settings, "moderation_flag_wait_attempts", 2)
    monkeypatch.setattr(mfc.settings, "moderation_flag_wait_interval_seconds", 0)

    async def _never_sleep_for_real(secs):
        return None

    monkeypatch.setattr(mfc.asyncio, "sleep", _never_sleep_for_real)

    async def _always_not_indexed(client, event):
        raise _RowNotYetIndexed("still missing")

    monkeypatch.setattr(mfc, "_apply", _always_not_indexed)

    with caplog.at_level("WARNING"):
        await mfc.run_moderation_flag_consumer(client=object())

    assert any("giving up" in r.message for r in caplog.records)
    # Never stalls the partition -- the next event (if any) still gets a chance to correct it.
    assert _FakeAIOKafkaConsumer.last_instance.commits == 1


@pytest.mark.asyncio
async def test_generic_failure_skips_the_extended_wait_loop(monkeypatch, caplog):
    """A real ArcadeDB failure (not the index-write race _RowNotYetIndexed
    exists for) must give up right after the fast retries -- burning the
    wait loop's 10x6s on it as well would stall this message for no benefit."""
    monkeypatch.setattr(mfc, "AIOKafkaConsumer", _FakeAIOKafkaConsumer)
    monkeypatch.setattr(mfc.settings, "kafka_max_attempts", 2)
    monkeypatch.setattr(mfc.settings, "moderation_flag_wait_attempts", 5)
    monkeypatch.setattr(mfc.settings, "moderation_flag_wait_interval_seconds", 6)

    sleeps: list[float] = []

    async def _record_sleep(secs):
        sleeps.append(secs)

    monkeypatch.setattr(mfc.asyncio, "sleep", _record_sleep)

    async def _always_broken(client, event):
        raise RuntimeError("ArcadeDB is down")

    monkeypatch.setattr(mfc, "_apply", _always_broken)

    with caplog.at_level("WARNING"):
        await mfc.run_moderation_flag_consumer(client=object())

    assert sleeps == []  # never entered the wait loop
    assert any("giving up" in r.message for r in caplog.records)
    assert _FakeAIOKafkaConsumer.last_instance.commits == 1
