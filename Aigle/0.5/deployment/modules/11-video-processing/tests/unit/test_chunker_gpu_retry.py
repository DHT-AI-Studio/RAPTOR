import importlib
import os
import subprocess
import sys

import pytest

_CHUNKING_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "video_chunking_service",
)


@pytest.fixture
def chunker(monkeypatch):
    saved = {n: sys.modules.pop(n) for n in ("config", "chunker") if n in sys.modules}
    sys.path.insert(0, _CHUNKING_DIR)
    try:
        mod = importlib.import_module("chunker")
        monkeypatch.setattr(mod.time, "sleep", lambda s: None)
        yield mod
    finally:
        sys.path.remove(_CHUNKING_DIR)
        for n in ("config", "chunker"):
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def _fake_run(stderr, calls):
    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, b"", stderr)
    return run


def test_non_transient_error_is_not_retried(chunker, monkeypatch):
    calls = []
    monkeypatch.setattr(chunker.subprocess, "run", _fake_run(b"Failed to inject frame into filter network: Function not implemented", calls))
    result = chunker._run_gpu_tier(["ffmpeg"], "Full-GPU normalization")
    assert result.returncode == 1
    assert len(calls) == 1


def test_transient_error_is_retried(chunker, monkeypatch):
    calls = []
    monkeypatch.setattr(chunker.subprocess, "run", _fake_run(b"CUDA_ERROR_OUT_OF_MEMORY: out of memory", calls))
    chunker._run_gpu_tier(["ffmpeg"], "Full-GPU normalization")
    assert len(calls) == chunker.NORMALIZE_GPU_RETRIES
