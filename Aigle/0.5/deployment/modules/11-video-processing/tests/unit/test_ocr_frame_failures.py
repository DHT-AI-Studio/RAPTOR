"""A failed OCR batch is retried frame by frame, and frames that still fail are counted, not passed off as "no text"."""
import asyncio
import importlib.util
import os
import sys
import types

import pytest

_OCR_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "worker", "services", "video_ocr_frame_service")


class _Image:
    shape = (720, 1280, 3)

    def __init__(self, name):
        self.name = name


class _OCR:
    """predict(): a call with several images fails when fail_batch; a single image fails when its name is in bad."""

    def __init__(self, fail_batch=False, bad=()):
        self.fail_batch, self.bad, self.calls = fail_batch, set(bad), []

    def predict(self, images):
        self.calls.append([i.name for i in images])
        if self.fail_batch and len(images) > 1:
            raise RuntimeError("The GPU dnn handle is nullptr")
        if any(i.name in self.bad for i in images):
            raise RuntimeError("bad frame")
        return [f"result-{i.name}" for i in images]


@pytest.fixture
def ocr_frame(monkeypatch):
    stubs = {
        "config": types.SimpleNamespace(OCR_BATCH_SIZE=16, OCR_CONFIDENCE_THRESHOLD=0.5, OCR_DET_MODEL="det",
                                        OCR_PRECISION="fp32", OCR_REC_MODEL="rec"),
        "paddleocr": types.SimpleNamespace(PaddleOCR=object),
        "langsmith": types.SimpleNamespace(traceable=lambda **kw: (lambda f: f)),
        "zhconv": types.SimpleNamespace(convert=lambda s, _: s),
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
        "cv2": types.SimpleNamespace(imread=lambda p: _Image(os.path.basename(p)), error=Exception),
        "numpy": sys.modules.get("numpy") or types.SimpleNamespace(ndarray=object),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("ocr_frame_under_test", os.path.join(_OCR_DIR, "ocr_frame.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(ocr_frame, tmp_path, ocr, frames=("scene_frame_001.jpg", "scene_frame_002.jpg", "scene_frame_003.jpg")):
    for name in frames:
        (tmp_path / name).write_bytes(b"jpg")
    processor = ocr_frame.VideoOCRFrameProcessor(output_dir=str(tmp_path / "out"))
    processor.ocr = ocr

    async def _no_init():
        return None

    async def _no_save(*a):
        return None

    processor.initialize_ocr = _no_init
    processor._save_ocr_frame_with_boxes = _no_save
    processor._extract_text_from_ocr_result = lambda result, height: {"text": f"text of {result}", "regions": {}}
    return asyncio.run(processor.process_scene_frames("req-1", "video.mp4", str(tmp_path), cleanup_after=False))


def test_a_working_batch_reports_no_failures(ocr_frame, tmp_path):
    result = _run(ocr_frame, tmp_path, _OCR())
    assert result["total_frames"] == 3 and result["failed_frames"] == 0
    assert all(r["text"] for r in result["ocr_results"].values())


def test_a_failed_batch_is_retried_frame_by_frame(ocr_frame, tmp_path):
    ocr = _OCR(fail_batch=True, bad={"scene_frame_002.jpg"})
    result = _run(ocr_frame, tmp_path, ocr)
    assert ocr.calls[1:] == [["scene_frame_001.jpg"], ["scene_frame_002.jpg"], ["scene_frame_003.jpg"]]
    frames = result["ocr_results"]
    assert frames["scene_frame_001.jpg"]["text"] and frames["scene_frame_003.jpg"]["text"]
    assert frames["scene_frame_002.jpg"]["text"] == "" and "bad frame" in frames["scene_frame_002.jpg"]["error"]
    assert result["failed_frames"] == 1


def test_when_every_frame_fails_all_are_counted(ocr_frame, tmp_path):
    names = ("scene_frame_001.jpg", "scene_frame_002.jpg")
    result = _run(ocr_frame, tmp_path, _OCR(fail_batch=True, bad=set(names)), frames=names)
    assert result["total_frames"] == 2 and result["failed_frames"] == 2
