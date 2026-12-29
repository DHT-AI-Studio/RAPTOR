"""W3C trace context carried outside HTTP: Kafka message headers."""
from __future__ import annotations


def context_from_kafka_headers(headers):
    """The producer's trace context from a Kafka record's headers; an empty context when there is none."""
    from opentelemetry.propagate import extract

    return extract({k: v.decode("latin-1") for k, v in (headers or ()) if isinstance(v, bytes)})
