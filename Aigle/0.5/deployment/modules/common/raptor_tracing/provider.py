"""The process-wide TracerProvider: OTLP/HTTP export to module 14's Tempo, keeping only request-rooted traces."""
from __future__ import annotations

import logging

from . import config

_logger = logging.getLogger(__name__)
_started = False


def server_rooted_sampler():
    """Record only traces that start at an incoming request; root client spans (health probes, background loops) drop."""
    from opentelemetry.sdk.trace.sampling import (
        Decision,
        ParentBased,
        Sampler,
        SamplingResult,
    )
    from opentelemetry.trace import SpanKind

    class _ServerRoot(Sampler):
        def should_sample(self, parent_context, trace_id, name, kind=None, attributes=None, links=None,
                          trace_state=None):
            decision = Decision.RECORD_AND_SAMPLE if kind == SpanKind.SERVER else Decision.DROP
            return SamplingResult(decision, attributes if decision == Decision.RECORD_AND_SAMPLE else None)

        def get_description(self) -> str:
            return "ServerRoot"

    return ParentBased(root=_ServerRoot())


def start(service_name: str) -> None:
    """Set the global TracerProvider once per process; later calls are no-ops."""
    global _started
    if _started:
        return
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    url = config.endpoint()
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service_name}), sampler=server_rooted_sampler())
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url)))
    trace.set_tracer_provider(provider)
    _started = True
    _logger.info("OpenTelemetry tracing enabled for %s, exporting to %s", service_name, url)
