"""BF05-27 (27-4): the archived cache_manager no longer unpickles data read from Redis.

base_cache.py used pickle.loads on whatever Redis returned, so anyone who could write to the
cache could run code in the reader. Values are now JSON; bytes that are not valid JSON (an
old pickle entry, or a tampered one) are a cache miss and are never executed.

The archive is not deployed and the package __init__ needs numpy, ollama and sentence_transformers,
so base_cache.py is loaded straight from its file. Only `redis` is needed. Run from this directory:
    python -m pytest tests/ -v
"""
import asyncio
import importlib.util
import os
import pickle
import re
from pathlib import Path

import pytest

_ARCHIVE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("archived_base_cache", _ARCHIVE / "cache_manager" / "base_cache.py")
base_cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base_cache)
BaseCache = base_cache.BaseCache


class FakeRedis:
    """Just enough of the sync and async Redis clients for BaseCache's get/set/mget/mset."""

    def __init__(self):
        self.data: dict[str, bytes] = {}

    def setex(self, key, ttl, value):
        self.data[key] = value

    def get(self, key):
        return self.data.get(key)

    def mget(self, keys):
        return [self.data.get(k) for k in keys]

    def pipeline(self):
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis):
        self.redis, self.ops = redis, []

    def setex(self, key, ttl, value):
        self.ops.append((key, value))

    def execute(self):
        for key, value in self.ops:
            self.redis.data[key] = value


class AsyncFakeRedis(FakeRedis):
    async def setex(self, key, ttl, value):
        self.data[key] = value

    async def get(self, key):
        return self.data.get(key)

    async def mget(self, keys):
        return [self.data.get(k) for k in keys]

    def pipeline(self):
        return AsyncFakePipeline(self)


class AsyncFakePipeline(FakePipeline):
    def setex(self, key, ttl, value):
        self.ops.append((key, value))

    async def execute(self):
        FakePipeline.execute(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def cache():
    c = BaseCache.__new__(BaseCache)  # skip the constructor: it only builds real Redis connections
    c.ttl, c.sync_client, c.async_client = 60, FakeRedis(), AsyncFakeRedis()
    return c


VALUES = [None, True, 0, 3.5, "text 中文", [1, "a", None], {"a": [1, 2], "b": {"c": "d"}}, "", [], {}]


@pytest.mark.parametrize("value", VALUES)
def test_values_round_trip_as_json(cache, value):
    cache.set("k", value)
    assert cache.sync_client.data["k"].decode("utf-8")  # readable JSON text, not a pickle
    assert cache.get("k") == value
    asyncio.run(cache.aset("a", value))
    assert asyncio.run(cache.aget("a")) == value


def test_batch_calls_round_trip(cache):
    items = {"x": {"n": 1}, "y": [1, 2, 3]}
    cache.mset(items)
    assert cache.mget(["x", "y", "missing"]) == [{"n": 1}, [1, 2, 3], None]
    asyncio.run(cache.amset(items))
    assert asyncio.run(cache.amget(["x", "y", "missing"])) == [{"n": 1}, [1, 2, 3], None]


def test_a_missing_key_is_a_miss(cache):
    assert cache.get("nope") is None
    assert asyncio.run(cache.aget("nope")) is None


def test_non_json_values_are_refused_instead_of_stored(cache):
    for bad in (object(), {1, 2}, b"bytes", lambda: 1):
        with pytest.raises(TypeError, match="JSON-serializable"):
            cache.set("k", bad)
    assert "k" not in cache.sync_client.data


class Boom:
    """Unpickling this runs os.system-style code: here it only creates a marker file."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path(self.marker).write_text, ("pwned",))


def test_a_pickled_payload_in_redis_is_never_executed(cache, tmp_path):
    marker = tmp_path / "marker"
    payload = pickle.dumps(Boom(str(marker)))
    cache.sync_client.data.update({"evil": payload})
    cache.async_client.data.update({"evil": payload})

    assert cache.get("evil") is None
    assert asyncio.run(cache.aget("evil")) is None
    assert cache.mget(["evil"]) == [None]
    assert asyncio.run(cache.amget(["evil"])) == [None]
    assert not marker.exists(), "the pickle payload was executed"


def test_garbage_bytes_are_a_miss(cache):
    cache.sync_client.data["bad"] = b"\xff\xfe not json"
    assert cache.get("bad") is None


def test_no_pickle_loads_anywhere_in_the_archive():
    offenders = []
    for path in _ARCHIVE.rglob("*.py"):
        if "tests" in path.relative_to(_ARCHIVE).parts:
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"\b(?:pickle|cPickle|_pickle)\.loads?\b|\bpickle\.Unpickler\b", code):
                offenders.append(f"{path.relative_to(_ARCHIVE)}:{n}")
    assert not offenders, f"unpickling is back: {offenders}"
    assert os.path.exists(_ARCHIVE / "cache_manager" / "base_cache.py")
