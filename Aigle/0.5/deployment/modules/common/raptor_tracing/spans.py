"""Traces for work no incoming request starts, such as one turn of a long-lived voice session."""
from __future__ import annotations

import contextlib

from . import config


@contextlib.contextmanager
def new_trace(name: str, attributes: dict | None = None):
    """Run the block in a span that starts its own trace (kind SERVER, so the sampler keeps it)."""
    if not config.enabled():
        yield None
        return
    from opentelemetry import context, trace
    from opentelemetry.trace import SpanKind

    attrs = {k: v for k, v in (attributes or {}).items() if v is not None}
    with trace.get_tracer("raptor").start_as_current_span(name, context=context.Context(), kind=SpanKind.SERVER,
                                                          attributes=attrs) as span:
        yield span
