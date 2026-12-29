"""Every log record written inside a recorded trace ends with ` trace_id=<id>`, so a log line leads to its trace."""
from __future__ import annotations

import logging

_installed = False


def _current_trace_id() -> str | None:
    from opentelemetry import trace

    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid and ctx.trace_flags.sampled else None


def instrument_logging() -> None:
    """Wrap the stdlib log record factory (and loguru's patcher); records outside a recorded trace are untouched."""
    global _installed
    if _installed:
        return
    previous = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        trace_id = _current_trace_id()
        record.trace_id = trace_id or ""
        if trace_id and isinstance(record.msg, str):
            record.msg = f"{record.msg} trace_id={trace_id}"
        return record

    logging.setLogRecordFactory(factory)
    _patch_loguru()
    _installed = True


def _patch_loguru() -> None:
    """loguru (21) bypasses the stdlib records; its patcher hook does the same there."""
    try:
        from loguru import logger
    except ImportError:
        return

    def patcher(record) -> None:
        trace_id = _current_trace_id()
        record["extra"]["trace_id"] = trace_id or ""
        if trace_id:
            record["message"] = f"{record['message']} trace_id={trace_id}"

    logger.configure(patcher=patcher)
