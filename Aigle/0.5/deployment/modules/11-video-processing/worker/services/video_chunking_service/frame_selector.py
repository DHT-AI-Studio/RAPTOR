# services/video_chunking_service/frame_selector.py

import logging
import os
import subprocess
from typing import Any

import cv2
from config import (
    BLUR_THRESHOLD,
    DIVERSITY_THRESHOLD,
    FRAME_SAMPLE_FPS,
    FRAMES_PER_MOMENT,
)

logger = logging.getLogger(__name__)


def extract_frames(video_path: str, start: float, end: float, output_dir: str) -> list[str]:
    """Extract frames at FRAME_SAMPLE_FPS from a video segment."""
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, "frame_%04d.jpg")
    cmd = [
        "ffmpeg", "-y",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-noautorotate",
        "-threads", "4",
        "-ss", str(start), "-to", str(end),
        "-i", video_path,
        "-vf", f"fps={FRAME_SAMPLE_FPS},hwdownload,format=nv12",
        "-q:v", "2",
        pattern,
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, timeout=60)
    frames = sorted(f for f in os.listdir(output_dir) if f.startswith("frame_") and f.endswith(".jpg"))

    if result.returncode != 0 or not frames:
        if result.returncode == 0:
            logger.warning("GPU frame extraction produced no frames, falling back to CPU")
        else:
            logger.warning(f"GPU frame extraction failed, falling back to CPU: {result.stderr.decode(errors='replace')}")
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start), "-to", str(end),
            "-i", video_path,
            "-vf", f"fps={FRAME_SAMPLE_FPS}",
            "-q:v", "2",
            pattern,
        ]
        cpu_result = subprocess.run(cmd, check=False, capture_output=True, timeout=60)
        if cpu_result.returncode != 0:
            logger.warning(f"CPU frame extraction failed: {cpu_result.stderr.decode(errors='replace')}")
        frames = sorted(f for f in os.listdir(output_dir) if f.startswith("frame_") and f.endswith(".jpg"))

    # Last resort: grab a single frame from the middle of the segment
    if not frames:
        mid = (start + end) / 2
        single = os.path.join(output_dir, "frame_0001.jpg")
        r = subprocess.run([
            "ffmpeg", "-y",
            "-ss", str(mid), "-i", video_path,
            "-frames:v", "1", "-q:v", "2", single,
        ], check=False, capture_output=True, timeout=30)
        if r.returncode == 0 and os.path.exists(single):
            logger.warning(f"Using single mid-segment frame as last resort for {start}-{end}s")
            frames = [single]
        else:
            logger.warning(f"All frame extraction attempts failed for {start}-{end}s")
    return [os.path.join(output_dir, f) for f in frames]


def _run_ffmpeg(cmd: list[str], timeout: float) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(cmd, check=False, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def extract_moment_frames(moments: list[dict[str, Any]], video_path: str) -> list[list[str]]:
    """One ffmpeg pass over the whole video at FRAME_SAMPLE_FPS instead of one per moment (each paying
    process start, CUDA init and a seek); frames are handed to the moment whose [start, end) holds them.
    A moment left with no frames gets [] and select_keyframes() extracts it the per-moment way."""
    if not moments:
        return []
    work = os.path.join(os.path.dirname(moments[0]["output_dir"]), "all_frames")
    os.makedirs(work, exist_ok=True)
    pattern = os.path.join(work, "f_%07d.jpg")
    timeout = 120 + float(moments[-1]["end_time"])
    gpu = ["ffmpeg", "-y", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-noautorotate", "-threads", "4",
           "-i", video_path, "-vf", f"fps={FRAME_SAMPLE_FPS},hwdownload,format=nv12",
           "-frame_pts", "1", "-q:v", "2", pattern]
    cpu = ["ffmpeg", "-y", "-i", video_path, "-vf", f"fps={FRAME_SAMPLE_FPS}", "-frame_pts", "1", "-q:v", "2", pattern]
    frames: list[str] = []
    for cmd in (gpu, cpu):
        result = _run_ffmpeg(cmd, timeout)
        frames = sorted(f for f in os.listdir(work) if f.startswith("f_") and f.endswith(".jpg"))
        if result is not None and result.returncode == 0 and frames:
            break
        logger.warning(f"Single-pass frame extraction ({'gpu' if cmd is gpu else 'cpu'}) failed, "
                       f"{'retrying on CPU' if cmd is gpu else 'falling back to per-moment extraction'}")
        for f in frames:
            os.remove(os.path.join(work, f))
        frames = []

    per_moment: list[list[str]] = [[] for _ in moments]
    starts = [float(m["start_time"]) for m in moments]
    for f in frames:
        t = int(f[2:-4]) / FRAME_SAMPLE_FPS
        i = next((k for k in range(len(moments) - 1, -1, -1) if starts[k] <= t), None)
        if i is None or t >= float(moments[i]["end_time"]):
            os.remove(os.path.join(work, f))
            continue
        out_dir = os.path.join(moments[i]["output_dir"], "frames")
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, f"frame_{len(per_moment[i]) + 1:04d}.jpg")
        os.replace(os.path.join(work, f), dst)
        per_moment[i].append(dst)
    try:
        os.rmdir(work)
    except OSError:
        pass
    return per_moment


def laplacian_variance(path: str) -> float:
    """Higher value = sharper frame."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def histogram_similarity(path_a: str, path_b: str) -> float:
    """Return similarity [0,1] between two frames using HSV histogram correlation."""
    img_a = cv2.imread(path_a)
    img_b = cv2.imread(path_b)
    if img_a is None or img_b is None:
        return 1.0  # treat as identical if unreadable
    hsv_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [50, 60], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))


def select_keyframes(moment: dict[str, Any], frames: list[str] | None = None) -> list[str]:
    """
    Extract frames (unless *frames* already holds this moment's), score by sharpness, then greedily select
    diverse keyframes: each additional keyframe must be visually different enough from already selected ones.
    """
    if not frames:
        frames = extract_frames(
            moment["video_path"],
            moment["start_time"],
            moment["end_time"],
            os.path.join(moment["output_dir"], "frames"),
        )

    if not frames:
        logger.warning(f"No frames extracted for moment {moment['moment_index']}")
        return []

    all_scored = sorted([(laplacian_variance(f), f) for f in frames], key=lambda x: x[0], reverse=True)
    scored = [(score, path) for score, path in all_scored if score >= BLUR_THRESHOLD]
    if not scored:
        logger.warning(f"All frames below blur threshold for moment {moment['moment_index']}, using sharpest available")
        scored = all_scored

    selected = []
    for _, path in scored:
        if len(selected) >= FRAMES_PER_MOMENT:
            break
        too_similar = any(
            histogram_similarity(path, sel) > DIVERSITY_THRESHOLD
            for sel in selected
        )
        if not too_similar:
            selected.append(path)

    # Fallback: if not enough diverse frames, fill with sharpest remaining
    if len(selected) < FRAMES_PER_MOMENT:
        for _, path in scored:
            if path not in selected:
                selected.append(path)
            if len(selected) >= FRAMES_PER_MOMENT:
                break

    # Sort by filename to preserve temporal order
    selected.sort(key=lambda p: os.path.basename(p))

    # Delete unselected frames to free disk space
    selected_set = set(selected)
    for f in frames:
        if f not in selected_set:
            try:
                os.remove(f)
            except OSError:
                pass

    logger.debug(
        f"Moment {moment['moment_index']}: {len(frames)} extracted, "
        f"{len(selected)} selected, {len(frames) - len(selected)} discarded"
    )
    return selected
