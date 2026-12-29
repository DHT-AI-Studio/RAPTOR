"""BF05-27 (27-7): the gateway logs in UTC and to stdout, with no log file.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_logging_config.py -v
"""
import logging
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.core.config import get_settings

# 2026-01-02 03:04:05 UTC
_CREATED = 1767323045.0
_UVICORN = ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi")


@pytest.fixture
def configured(tmp_path, monkeypatch):
    """Run configure_logging in an empty directory, then put the logging state back."""
    from app import main

    monkeypatch.chdir(tmp_path)
    saved_root = (logging.root.level, list(logging.root.handlers))
    saved = {n: (list(logging.getLogger(n).handlers), logging.getLogger(n).level,
                 logging.getLogger(n).propagate) for n in _UVICORN}
    try:
        yield lambda **update: main.configure_logging(
            get_settings().model_copy(update={"log_level": "INFO", "guardrail_log_level": "", **update}))
    finally:
        logging.root.setLevel(saved_root[0])
        logging.root.handlers[:] = saved_root[1]
        for n, (handlers, level, propagate) in saved.items():
            lg = logging.getLogger(n)
            lg.handlers, lg.propagate = handlers, propagate
            lg.setLevel(level)


def _record() -> logging.LogRecord:
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, "hello", None, None)
    record.created = _CREATED
    return record


def test_timestamps_are_utc(configured):
    configured()
    line = logging.root.handlers[0].format(_record())
    assert line == "2026-01-02 03:04:05Z - INFO - app.test - hello"


def test_logs_go_to_stdout(configured):
    configured()
    handlers = logging.root.handlers
    assert len(handlers) == 1
    assert isinstance(handlers[0], logging.StreamHandler) and handlers[0].stream is sys.stdout
    for name in _UVICORN:
        assert logging.getLogger(name).handlers == handlers


def test_no_log_file_is_written(configured, tmp_path):
    configured()
    logging.getLogger("app.test").warning("something happened")
    assert not any(isinstance(h, logging.FileHandler) for h in logging.root.handlers)
    assert list(tmp_path.iterdir()) == []


def test_a_line_reaches_stdout(configured, capsys):
    configured()
    logging.getLogger("app.test").info("visible on stdout")
    captured = capsys.readouterr()
    assert "visible on stdout" in captured.out
    assert captured.out.split(" - ")[0].endswith("Z")
    assert "visible on stdout" not in captured.err


def test_log_level_still_applies(configured):
    configured(log_level="WARNING")
    assert logging.root.level == logging.WARNING
