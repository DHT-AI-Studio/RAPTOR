"""audio_recognizer_service/sync_api.py's _run_summary(): process_summary()
returns (text, flag) since GB-6 -- the sync endpoint has no asset/version
context to report the flag against, so it must unpack and return the text
alone, not the whole tuple (a str annotation but an actual tuple object)."""
from __future__ import annotations

from unittest.mock import MagicMock


def test_run_summary_unpacks_the_tuple_and_returns_only_the_text(tmp_path, monkeypatch):
    import sync_api

    monkeypatch.setattr(sync_api.Path, "mkdir", lambda *a, **kw: None)
    monkeypatch.setattr(sync_api.Path, "write_text", lambda *a, **kw: None)
    monkeypatch.setattr(sync_api.Path, "unlink", lambda *a, **kw: None)

    summarizer = MagicMock()
    summarizer.process_summary.return_value = ("real summary text", {"category": "S5", "direction": "output"})

    result = sync_api._run_summary(summarizer, [{"payload": {"text": "x"}}], "req-1")

    assert result == "real summary text"
    assert isinstance(result, str)
