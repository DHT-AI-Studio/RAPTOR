"""Kafka: producer spans and trace headers on every aiokafka send, and a CONSUMER span around each message's work."""
from __future__ import annotations

from .. import config
from ..propagation import context_from_kafka_headers


def instrument_kafka() -> None:
    """aiokafka sends get producer spans and carry the trace in their headers; a no-op without aiokafka."""
    try:
        from opentelemetry.instrumentation.aiokafka import AIOKafkaInstrumentor
    except ImportError:
        return
    AIOKafkaInstrumentor().instrument()


def _message_ids(value) -> dict:
    if not isinstance(value, dict):
        return {}
    payload = value.get("payload") if isinstance(value.get("payload"), dict) else value
    ids = {"correlation_id": value.get("correlation_id"), "version_id": payload.get("version_id")}
    return {f"raptor.{k}": str(v) for k, v in ids.items() if v}


async def consume(message, handling):
    """Await `handling` (one Kafka message's work) in a CONSUMER span under the producer's trace, if any."""
    if not config.enabled():
        return await handling
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    attrs = {"messaging.system": "kafka", "messaging.destination.name": message.topic,
             "messaging.operation.type": "process", **_message_ids(getattr(message, "value", None))}
    with trace.get_tracer("raptor.kafka").start_as_current_span(
            f"process {message.topic}", context=context_from_kafka_headers(getattr(message, "headers", None)),
            kind=SpanKind.CONSUMER, attributes=attrs):
        return await handling
