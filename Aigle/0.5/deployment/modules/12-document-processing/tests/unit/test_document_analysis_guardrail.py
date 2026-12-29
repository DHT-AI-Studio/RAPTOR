"""CM-4 parity: document_analysis_service's own contextual-prefix batch call
is flagged (not silently discarded) when module 07's guardrail blocks it.
Mirrors module 11's test_moments_payload_offloading.py contextualize tests --
document_analysis_service/config.py collides by name with
document_orchestrator_service's own (already on this test suite's sys.path),
so this swaps sys.modules in and back out around the import, same pattern.

Run from 12-document-processing/:
    python -m pytest tests/unit/test_document_analysis_guardrail.py -v
"""
from __future__ import annotations

import os
import sys
import types

import pytest

_SERVICE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "worker", "services", "document_analysis_service",
)


@pytest.fixture
def analysis_module(monkeypatch):
    """document_analysis.py's own `processors` package pulls in torch/docling
    for its VLM/OCR classes, not installed in this shared test env (see
    CLAUDE.md on module-specific heavy deps) and irrelevant to what's tested
    here (_generate_batch_context/_apply_contextual_chunking use neither) --
    stubbed out so the import succeeds without them."""
    names = ("config", "document_analysis", "message_utils", "source_dates", "processors")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    monkeypatch.syspath_prepend(_SERVICE_DIR)
    stub = types.ModuleType("processors")
    for cls_name in ("CSVXLSXProcessor", "HTMLProcessor", "OfficeDocumentProcessor",
                     "PDFOCRProcessor", "TxtProcessor", "VLMAnnotator"):
        setattr(stub, cls_name, type(cls_name, (), {}))
    monkeypatch.setitem(sys.modules, "processors", stub)
    import document_analysis as da
    yield da
    for n in names:
        sys.modules.pop(n, None)
    sys.modules.update(saved)


def _client(analysis_module):
    """A DocumentAnalysisClient with just enough set to call _generate_batch_context."""
    c = analysis_module.DocumentAnalysisClient.__new__(analysis_module.DocumentAnalysisClient)
    c.inference_url = "http://inference"
    c.inference_model = "m"
    c.inference_think = False
    c.num_ctx = 4096
    return c


class _FakeResponse:
    def __init__(self, status_code, body, headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {"content-type": "application/json"}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")


def test_blocked_batch_returns_categories_not_an_exception(analysis_module, monkeypatch):
    client = _client(analysis_module)
    body = {"detail": {"error_type": "PolicyViolationError", "category": "S9,S1", "direction": "input"}}
    monkeypatch.setattr(analysis_module.requests, "post", lambda *a, **kw: _FakeResponse(400, body))

    contexts, categories = client._generate_batch_context("doc", ["a", "b"], [3, 4], "f.pdf")

    assert contexts == ["", ""]
    assert categories == ["S9", "S1"]


def test_transient_failure_returns_no_categories(analysis_module, monkeypatch):
    client = _client(analysis_module)
    monkeypatch.setattr(analysis_module.requests, "post", lambda *a, **kw: _FakeResponse(500, {"detail": "boom"}))

    contexts, categories = client._generate_batch_context("doc", ["a"], [0], "f.pdf")

    assert contexts == [""] and categories == []


def test_clean_success_returns_no_categories(analysis_module, monkeypatch):
    client = _client(analysis_module)
    body = {"result": {"response": '[{"index": 0, "context": "intro"}]'}}
    monkeypatch.setattr(analysis_module.requests, "post", lambda *a, **kw: _FakeResponse(200, body))

    contexts, categories = client._generate_batch_context("doc", ["a"], [0], "f.pdf")

    assert contexts == ["intro"] and categories == []


def test_apply_contextual_chunking_stamps_every_chunk_in_a_blocked_batch(analysis_module, monkeypatch):
    client = _client(analysis_module)
    body = {"detail": {"error_type": "PolicyViolationError", "category": "S9", "direction": "input"}}
    monkeypatch.setattr(analysis_module.requests, "post", lambda *a, **kw: _FakeResponse(400, body))
    monkeypatch.setattr(analysis_module, "CONTEXTUAL_BATCH_SIZE", 10)
    monkeypatch.setattr(analysis_module, "CONTEXTUAL_DOC_CHARS", 100000)

    chunks = [{"payload": {"text": f"chunk {i}", "filename": "f.pdf"}} for i in range(3)]
    client._apply_contextual_chunking(chunks, full_text="whole doc", filename="f.pdf")

    for chunk in chunks:
        assert chunk["payload"]["contextual_block_categories"] == ["S9"]
        assert "[CONTEXT]" not in chunk["payload"]["text"]
