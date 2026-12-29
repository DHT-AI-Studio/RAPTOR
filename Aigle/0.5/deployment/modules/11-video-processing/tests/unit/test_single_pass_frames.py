import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_CHUNKING_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "video_chunking_service",
)
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@pytest.fixture
def fs():
    saved = {n: sys.modules.pop(n) for n in ("config", "frame_selector") if n in sys.modules}
    sys.path.insert(0, _CHUNKING_DIR)
    try:
        yield importlib.import_module("frame_selector")
    finally:
        sys.path.remove(_CHUNKING_DIR)
        for n in ("config", "frame_selector"):
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def _moments(tmp_path, spans):
    return [{"moment_index": i, "start_time": s, "end_time": e, "output_dir": str(tmp_path / "req" / f"moment_{i}"),
             "video_path": str(tmp_path / "v.mp4")} for i, (s, e) in enumerate(spans)]


def _video(tmp_path, seconds):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25", "-t", str(seconds),
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", str(tmp_path / "v.mp4")], check=True)


def test_single_pass_gives_each_moment_the_same_frames_as_per_moment_extraction(fs, tmp_path):
    _video(tmp_path, 25.4)
    moments = _moments(tmp_path, [(0, 10), (10, 20), (20, 25.4)])
    per_moment = fs.extract_moment_frames(moments, str(tmp_path / "v.mp4"))
    assert [len(p) for p in per_moment] == [10, 10, 5]
    assert not (tmp_path / "req" / "all_frames").exists()
    for m, frames in zip(moments, per_moment):
        ref = fs.extract_frames(m["video_path"], m["start_time"], m["end_time"], str(tmp_path / "ref" / str(m["moment_index"])))
        assert [Path(a).read_bytes() for a in frames] == [Path(b).read_bytes() for b in ref]


def test_unreadable_video_leaves_moments_to_per_moment_fallback(fs, tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"not a video")
    moments = _moments(tmp_path, [(0, 10)])
    assert fs.extract_moment_frames(moments, str(tmp_path / "v.mp4")) == [[]]
