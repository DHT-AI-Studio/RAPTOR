"""Carry the current trace into threads, so run_in_executor / ThreadPoolExecutor work stays in it."""
from __future__ import annotations


def instrument_thread_pools() -> None:
    """A no-op where opentelemetry-instrumentation-threading is not installed."""
    try:
        from opentelemetry.instrumentation.threading import ThreadingInstrumentor
    except ImportError:
        return
    ThreadingInstrumentor().instrument()
