"""Segments rebuilt from stored Chunk rows: the same evidence, order and metadata the upload path gives."""
from __future__ import annotations

from app.services.temporal_reextract import segments_from_chunks

_DOC = "[FILENAME] android_2011.txt [/FILENAME]\n[CONTEXT] A history. [/CONTEXT]\n[CHUNK] Google bought Android in 2005. [/CHUNK]"
_PREFIX = "A talk about phones in 2011"
_MOMENT = f"contextual:{{{_PREFIX}}} / asr:{{we shipped it in March 2009}}"


def test_document_chunks_keep_only_the_chunk_text_in_chunk_order():
    rows = [{"chunk_id": "c2", "type": "documents", "embedding_type": "text", "text": "Later text.", "chunk_index": 2,
             "page_numbers": [3, 4], "section_heading": "History"},
            {"chunk_id": "s", "type": "documents", "embedding_type": "summary", "text": "A summary from 2020."},
            {"chunk_id": "c1", "type": "documents", "embedding_type": "text", "text": _DOC, "chunk_index": 1},
            {"chunk_id": "blank", "type": "documents", "embedding_type": "text", "text": "  ", "chunk_index": 0}]
    media, segments, source_anchor = segments_from_chunks(rows, "Asia/Taipei")
    assert media == "documents"
    assert [(s.chunk_id, s.seq, s.text) for s in segments] == [
        ("c1", 0, "Google bought Android in 2005."), ("c2", 1, "Later text.")]
    assert _DOC[segments[0].text_offset:].startswith("Google bought Android in 2005.")
    assert (segments[1].page, segments[1].heading) == ("3,4", "History")
    assert source_anchor.time is None and source_anchor.reason is None


def test_a_video_moment_loses_its_written_context_and_keeps_its_times():
    rows = [{"chunk_id": "m0", "type": "videos", "embedding_type": "text", "text": _MOMENT, "contextual_text": _PREFIX,
             "chunk_index": 0, "start_sec": 12.5, "end_sec": 20}]
    _, [seg], _ = segments_from_chunks(rows, "Asia/Taipei")
    assert seg.text == "asr:{we shipped it in March 2009}"
    assert _MOMENT[seg.text_offset:] == seg.text
    assert (seg.media_start_ms, seg.media_end_ms) == (12500, 20000)


def test_a_video_moment_that_is_only_its_context_is_skipped():
    rows = [{"chunk_id": "m0", "type": "videos", "embedding_type": "text", "contextual_text": _PREFIX,
             "text": f"contextual:{{{_PREFIX}}} / "}]
    assert segments_from_chunks(rows, "UTC")[1] == []


def test_the_capture_time_comes_from_a_chunk_else_the_source():
    rows = [{"chunk_id": "c1", "type": "documents", "embedding_type": "text", "text": "Text.", "chunk_index": 0}]
    source = {"capture_time": "2011-03-02T10:00:00+08:00", "capture_time_source": "pdf_creation_date"}
    _, _, from_source = segments_from_chunks(rows, "Asia/Taipei", source)
    assert from_source.time.startswith("2011-03-02") and from_source.source == "pdf_creation_date"

    stamped = [{**rows[0], "capture_time": "2012-05-06T10:00:00+08:00", "capture_time_source": "docx_core_created"}]
    _, _, from_chunk = segments_from_chunks(stamped, "Asia/Taipei", source)
    assert from_chunk.time.startswith("2012-05-06") and from_chunk.source == "docx_core_created"

    _, _, bad = segments_from_chunks(rows, "UTC", {"capture_time": "1970-01-01T00:00:00Z",
                                                   "capture_time_source": "pdf_creation_date"})
    assert bad.time is None and bad.reason == "placeholder_capture_time"


def test_the_list_prints_one_line_per_source_and_a_total():
    from app.services.temporal_reextract import _table
    rows = [{"version_id": "v-old", "type": "videos", "chunks": 60, "facts": 3, "old_facts": 3,
             "reason": "old_facts", "filename": "talk.mp4"},
            {"version_id": "v-new", "type": None, "chunks": 2, "facts": 0, "old_facts": 0,
             "reason": "no_facts", "filename": None}]
    lines = _table(rows).splitlines()
    assert lines[0].split() == ["version_id", "type", "chunks", "facts", "old", "reason", "filename"]
    assert lines[1].split() == ["v-old", "videos", "60", "3", "3", "old_facts", "talk.mp4"]
    assert lines[2].split() == ["v-new", "-", "2", "0", "0", "no_facts", "-"]
    assert lines[-1] == "2 source(s) to re-extract, 62 chunks in all"
