import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "app"))

import pytest
from services.hf_models import load_cached_first


def test_cached_model_loads_without_the_hub():
    seen = []
    load_cached_first(lambda name, **kw: seen.append(kw), "m", device="cpu")
    assert seen == [{"local_files_only": True, "device": "cpu"}]


def test_uncached_model_falls_back_to_download():
    seen = []

    def factory(name, **kw):
        seen.append(kw)
        if kw.get("local_files_only"):
            raise OSError("not cached")

    load_cached_first(factory, "m", device="cpu")
    assert seen == [{"local_files_only": True, "device": "cpu"}, {"device": "cpu"}]


def test_load_errors_other_than_a_cache_miss_propagate():
    def factory(name, **kw):
        raise RuntimeError("CUDA error: out of memory")

    with pytest.raises(RuntimeError):
        load_cached_first(factory, "m")
