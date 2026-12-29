"""Training jobs need an owner: list/status/cancel/delete must not cross between
users, and listing a user's own jobs must not scan every job on the platform.

Uses fakeredis (in-process, no real server needed) -- same pattern already used
by 26-memory-service's own async Redis tests.
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time

import pytest
from fakeredis import FakeAsyncRedis, FakeStrictRedis

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.core.training_job_manager import (
    CancelToken,
    TrainingJob,
    TrainingJobManager,
    _redis_key,
    _user_jobs_key,
)
from src.training.models.job_submission import TrainingJobSubmission
from src.training.models.trainer_config import DatasetConfig, TrainerConfig


def _submission(name: str) -> TrainingJobSubmission:
    return TrainingJobSubmission(
        task_type="instruction", select_multiple_gpus=False, vram_budget_gb=1.0,
        training_config=TrainerConfig(experiment_name=name),
        dataset_config=DatasetConfig(dataset_name_or_path="dummy"),
    )


async def _make_queue() -> asyncio.Queue:
    return asyncio.Queue()


async def _make_event() -> asyncio.Event:
    return asyncio.Event()


async def _make_fake_redis() -> FakeAsyncRedis:
    return FakeAsyncRedis(decode_responses=True)


@pytest.fixture
def manager():
    """A TrainingJobManager wired to a fake Redis, with none of __init__'s
    background threads/GPU/MLflow startup -- just the attributes the methods
    under test actually touch."""
    mgr = object.__new__(TrainingJobManager)
    mgr.job_ttl = 3600
    mgr.lock = threading.Lock()
    mgr.pending_queue = {}
    mgr.running_jobs = {}
    mgr.running_tasks = {}
    mgr.backup_dir = None

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=lambda: (asyncio.set_event_loop(loop), loop.run_forever()), daemon=True)
    thread.start()
    mgr._async_loop = loop
    mgr._async_thread = thread
    # Built on `loop` itself (not here), same reason _redis_save_queue/_scheduler_wakeup
    # already are: an asyncio-backed object must be constructed on the loop it'll be
    # awaited from, not whatever loop happens to be current in the fixture's own thread.
    mgr.redis_client = asyncio.run_coroutine_threadsafe(_make_fake_redis(), loop).result(5)
    mgr._redis_save_queue = asyncio.run_coroutine_threadsafe(_make_queue(), loop).result(5)
    mgr._scheduler_wakeup = asyncio.run_coroutine_threadsafe(_make_event(), loop).result(5)

    yield mgr

    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)


def test_training_job_to_dict_from_dict_round_trip_includes_branch_id():
    job = TrainingJob("job-1", {"task_type": "instruction"}, gpu_id=0, branch_id="alice")
    restored = TrainingJob.from_dict(job.to_dict())
    assert restored.branch_id == "alice"


def test_training_job_from_dict_tolerates_jobs_persisted_before_branch_id_existed():
    legacy = {"job_id": "job-1", "config": {}, "gpu_id": -1, "status": "completed"}
    assert TrainingJob.from_dict(legacy).branch_id is None


def test_training_index_prefix_does_not_collide_with_the_processing_cache_index():
    """09-12/13's own per-user index is "user_jobs:{branch_id}" on the same Redis --
    this module's index must use a different prefix or the two would mix."""
    assert not _user_jobs_key("alice").startswith("user_jobs:")
    assert _user_jobs_key("alice") == "training_user_jobs:alice"


def test_submit_job_stores_and_indexes_the_owner(manager):
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp-a"), "alice"), manager._async_loop
    ).result(5)

    job = asyncio.run_coroutine_threadsafe(
        manager._load_job_from_redis_async(job_id), manager._async_loop
    ).result(5)
    assert job.branch_id == "alice"

    members = asyncio.run_coroutine_threadsafe(
        manager.redis_client.smembers(_user_jobs_key("alice")), manager._async_loop
    ).result(5)
    assert _redis_key(job_id) in members


def test_list_jobs_only_returns_the_callers_own_jobs(manager):
    loop = manager._async_loop
    asyncio.run_coroutine_threadsafe(manager.async_submit_job(_submission("a1"), "alice"), loop).result(5)
    asyncio.run_coroutine_threadsafe(manager.async_submit_job(_submission("a2"), "alice"), loop).result(5)
    asyncio.run_coroutine_threadsafe(manager.async_submit_job(_submission("b1"), "bob"), loop).result(5)

    alice_jobs = asyncio.run_coroutine_threadsafe(manager.async_list_jobs(branch_id="alice"), loop).result(5)
    bob_jobs = asyncio.run_coroutine_threadsafe(manager.async_list_jobs(branch_id="bob"), loop).result(5)

    assert len(alice_jobs) == 2
    assert len(bob_jobs) == 1
    assert {j["job_id"] for j in alice_jobs}.isdisjoint({j["job_id"] for j in bob_jobs})


def test_list_jobs_prunes_stale_index_entries_instead_of_returning_them(manager):
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp"), "alice"), loop
    ).result(5)
    # Simulate the job's own key expiring/being deleted while the index entry survives.
    asyncio.run_coroutine_threadsafe(manager.redis_client.delete(_redis_key(job_id)), loop).result(5)

    jobs = asyncio.run_coroutine_threadsafe(manager.async_list_jobs(branch_id="alice"), loop).result(5)
    assert jobs == []

    members = asyncio.run_coroutine_threadsafe(
        manager.redis_client.smembers(_user_jobs_key("alice")), loop
    ).result(5)
    assert members == set()


def test_list_jobs_reverifies_ownership_even_if_the_index_is_wrong(manager):
    """Defense in depth: a key pointing to someone else's job must never be
    returned, even if it somehow ended up in this user's index."""
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp"), "bob"), loop
    ).result(5)
    # Pollute alice's index with bob's job key.
    asyncio.run_coroutine_threadsafe(
        manager.redis_client.sadd(_user_jobs_key("alice"), _redis_key(job_id)), loop
    ).result(5)

    jobs = asyncio.run_coroutine_threadsafe(manager.async_list_jobs(branch_id="alice"), loop).result(5)
    assert jobs == []


def test_get_job_hides_a_job_owned_by_someone_else(manager):
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp"), "alice"), loop
    ).result(5)

    assert manager.get_job(job_id, "alice") is not None
    assert manager.get_job(job_id, "bob") is None
    assert manager.get_job("no-such-job", "alice") is None
    # Unscoped (internal) callers still see it -- no branch_id means no filter.
    assert manager.get_job(job_id) is not None


def test_cancel_job_refuses_to_cancel_someone_elses_queued_job(manager):
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp"), "alice"), loop
    ).result(5)
    manager.pending_queue[job_id] = asyncio.run_coroutine_threadsafe(
        manager._load_job_from_redis_async(job_id), loop
    ).result(5)

    assert manager.cancel_job(job_id, "bob") is False
    # Not removed from the queue by the failed attempt.
    assert job_id in manager.pending_queue

    assert manager.cancel_job(job_id, "alice") is True
    assert job_id not in manager.pending_queue


def test_cancel_job_refuses_to_cancel_someone_elses_running_job(manager):
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp"), "alice"), loop
    ).result(5)
    # Mirror what the real scheduler does when it starts a job: pop it out of
    # pending_queue into running_jobs -- never leave it in both.
    job = manager.pending_queue.pop(job_id)
    manager.running_jobs[job_id] = job

    assert manager.cancel_job(job_id, "bob") is False
    assert manager.running_jobs[job_id].status != "cancelled"

    assert manager.cancel_job(job_id, "alice") is True
    assert manager.running_jobs[job_id].status == "cancelled"


def test_delete_job_refuses_to_delete_someone_elses_job(manager):
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(
        manager.async_submit_job(_submission("exp"), "alice"), loop
    ).result(5)
    # Move it to a terminal state first -- a plain (non-force) delete of a
    # "queued" job is refused regardless of ownership, which isn't what this
    # test is about. (force_cancel=True's own cancel-then-delete path has a
    # separate, pre-existing cross-thread bug unrelated to ownership -- not
    # exercised here.)
    job = asyncio.run_coroutine_threadsafe(manager._load_job_from_redis_async(job_id), loop).result(5)
    job.status = "completed"
    asyncio.run_coroutine_threadsafe(manager._save_job_to_redis_immediate_async(job), loop).result(5)

    deleted_as_bob = asyncio.run_coroutine_threadsafe(
        manager.async_delete_job(job_id, branch_id="bob"), loop
    ).result(5)
    assert deleted_as_bob is False
    # Still there -- bob's attempt must not have removed it.
    assert asyncio.run_coroutine_threadsafe(
        manager._load_job_from_redis_async(job_id), loop
    ).result(5) is not None

    deleted_as_alice = asyncio.run_coroutine_threadsafe(
        manager.async_delete_job(job_id, branch_id="alice"), loop
    ).result(5)
    assert deleted_as_alice is True


def test_force_deleting_a_queued_job_does_not_crash(manager):
    """async_delete_job's force_cancel branch used to call the sync cancel_job(),
    which calls _sync_call() -- but async_delete_job itself always runs on
    _async_loop's own thread (entered via delete_job() -> _sync_call(...)), and
    _sync_call() refuses to run again from that same thread. Fixed by giving
    async_delete_job an async-safe cancel path (_cancel_job_async) instead of
    going through cancel_job(). Live-confirmed (2026-12-02) by force-deleting a
    genuinely queued job through the real HTTP API -- this reproduces the same
    shape without needing a second job to occupy the GPU."""
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(manager.async_submit_job(_submission("exp")), loop).result(5)
    deleted = asyncio.run_coroutine_threadsafe(
        manager.async_delete_job(job_id, force_cancel=True), loop
    ).result(5)
    assert deleted is True


def test_force_deleting_a_queued_job_does_not_resurrect_it(manager):
    """cancel_job()'s own Redis write is fire-and-forget (queued, not awaited) --
    a delete immediately following it could race ahead of that write and then
    have the write land afterwards, resurrecting the just-deleted key. Fixed by
    _cancel_job_async() awaiting the write directly before async_delete_job
    proceeds to delete. Live-confirmed (2026-12-02): before this fix, the key
    came back (GET returned 200 with the stale job) moments after a 200 delete."""
    loop = manager._async_loop
    job_id = asyncio.run_coroutine_threadsafe(manager.async_submit_job(_submission("exp")), loop).result(5)
    asyncio.run_coroutine_threadsafe(manager.async_delete_job(job_id, force_cancel=True), loop).result(5)
    # Give any stray queued write a chance to land before checking it stayed gone.
    time.sleep(0.5)
    assert asyncio.run_coroutine_threadsafe(
        manager._load_job_from_redis_async(job_id), loop
    ).result(5) is None


def test_cancel_token_treats_a_missing_key_as_cancelled(monkeypatch):
    """A force-deleted job's key is gone entirely rather than marked "cancelled" --
    CancelToken.is_cancelled() must treat that the same way, or a subprocess whose
    key was deleted while it was still running would never stop."""
    # CancelToken.__init__ calls make_redis_client(redis_url, password) -- imported
    # by name into training_job_manager's own namespace, so that's what needs patching,
    # not redis_factory.make_redis_client itself.
    monkeypatch.setattr(
        "src.core.training_job_manager.make_redis_client",
        lambda url, password: FakeStrictRedis(decode_responses=True),
    )
    token = CancelToken("no-such-job", "redis://fake/0", None)
    assert token.is_cancelled() is True
