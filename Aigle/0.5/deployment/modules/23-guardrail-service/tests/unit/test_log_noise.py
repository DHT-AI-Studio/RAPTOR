"""Routine healthcheck / scrape / transport log lines are silenced at every level, DEBUG included;
failures and application loggers stay visible."""
from __future__ import annotations

import logging

import pytest
from app import main


def _access(path: str, status: int, method: str = "GET") -> logging.LogRecord:
    return logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 1,
        '%s - "%s %s HTTP/%s" %d', ("127.0.0.1:1", method, path, "1.1", status), None,
    )


def _httpx(method: str, url: str, status_line: str) -> logging.LogRecord:
    return logging.LogRecord(
        "httpx", logging.INFO, __file__, 1,
        'HTTP Request: %s %s "%s"', (method, url, status_line), None,
    )


@pytest.fixture(autouse=True)
def _restore_filters():
    names = ("uvicorn.access", "httpx")
    saved = {n: list(logging.getLogger(n).filters) for n in names}
    yield
    for n in names:
        lg = logging.getLogger(n)
        lg.filters[:] = saved[n]


def test_successful_health_access_line_is_dropped():
    assert main._HealthAccessFilter().filter(_access("/health", 200)) is False


def test_failed_health_and_other_paths_are_kept():
    f = main._HealthAccessFilter()
    assert f.filter(_access("/health", 503)) is True
    assert f.filter(_access("/guardrail/policy/decide", 200)) is True
    assert f.filter(_access("/health", 200, method="POST")) is True


def test_ollama_tags_200_is_dropped_but_failures_and_other_urls_kept():
    f = main._OllamaTagsFilter()
    assert f.filter(_httpx("GET", "http://o:11434/api/tags", "HTTP/1.1 200 OK")) is False
    assert f.filter(_httpx("GET", "http://o:11434/api/tags", "HTTP/1.1 500 Internal Server Error")) is True
    assert f.filter(_httpx("POST", "http://o:11434/api/chat", "HTTP/1.1 200 OK")) is True


def test_configure_installs_filters_once_at_every_level_including_debug():
    for level in ("INFO", "INFO", "DEBUG", "DEBUG"):
        main._configure_routine_log_filters(level)
        for name, cls in (("uvicorn.access", main._HealthAccessFilter), ("httpx", main._OllamaTagsFilter)):
            assert sum(isinstance(f, cls) for f in logging.getLogger(name).filters) == 1, (level, name)


def test_successful_metrics_scrape_is_dropped_but_failures_kept():
    f = main._HealthAccessFilter()
    assert f.filter(_access("/metrics", 200)) is False
    assert f.filter(_access("/metrics", 500)) is True


@pytest.mark.parametrize("name", ["httpcore", "httpcore.http11", "httpcore.connection", "hpack", "aiokafka", "asyncio"])
def test_transport_loggers_stay_quiet_even_at_debug(name):
    saved_root = logging.root.level
    try:
        main._configure_logging("DEBUG")
        assert not logging.getLogger(name).isEnabledFor(logging.INFO)
        assert logging.getLogger(name).isEnabledFor(logging.WARNING)
        # application loggers still follow LOG_LEVEL
        assert logging.getLogger("app.core.service_auth").isEnabledFor(logging.DEBUG)
    finally:
        logging.root.setLevel(saved_root)


def test_filter_works_through_real_logger(caplog):
    main._configure_routine_log_filters("INFO")
    lg = logging.getLogger("httpx")
    with caplog.at_level(logging.INFO, logger="httpx"):
        lg.info('HTTP Request: %s %s "%s"', "GET", "http://o:11434/api/tags", "HTTP/1.1 200 OK")
        lg.info('HTTP Request: %s %s "%s"', "GET", "http://o:11434/api/tags", "HTTP/1.1 502 Bad Gateway")
    assert [r.getMessage() for r in caplog.records if r.name == "httpx"] == [
        'HTTP Request: GET http://o:11434/api/tags "HTTP/1.1 502 Bad Gateway"'
    ]
