"""The completion message and the temporal job stay in the upload's trace."""
import asyncio

import pytest
from aiokafka.errors import KafkaError
from app.services import kafka_consumer, temporal_jobs
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

_tracer = TracerProvider().get_tracer("test")


def _trace_id() -> int:
    return trace.get_current_span().get_span_context().trace_id


class _Producer:
    def __init__(self, fail: bool = False):
        self.sent, self.fail = [], fail

    async def send_and_wait(self, topic, value):
        if self.fail:
            raise KafkaError("broker down")
        self.sent.append((topic, value, _trace_id()))


@pytest.mark.asyncio
async def test_the_completion_is_published_inside_the_message_trace(monkeypatch):
    async def handled(client, redis, value):
        return {"correlation_id": "c-1"}

    monkeypatch.setattr(kafka_consumer, "_handle_message", handled)
    producer = _Producer()
    with _tracer.start_as_current_span("process personal-index-requests") as span:
        await kafka_consumer._index_and_announce(None, None, producer, {})
    [(topic, value, sent_in)] = producer.sent
    assert topic == kafka_consumer.settings.kafka_topic_completed and value == {"correlation_id": "c-1"}
    assert sent_in == span.get_span_context().trace_id


@pytest.mark.asyncio
async def test_no_completion_means_nothing_is_published(monkeypatch):
    async def duplicate(client, redis, value):
        return None

    monkeypatch.setattr(kafka_consumer, "_handle_message", duplicate)
    producer = _Producer()
    await kafka_consumer._index_and_announce(None, None, producer, {})
    assert producer.sent == []


@pytest.mark.asyncio
async def test_a_failed_completion_publish_is_logged_not_retried(monkeypatch):
    async def handled(client, redis, value):
        return {"correlation_id": "c-1"}

    monkeypatch.setattr(kafka_consumer, "_handle_message", handled)
    await kafka_consumer._index_and_announce(None, None, _Producer(fail=True), {})   # no raise: no retry, no re-index


@pytest.mark.asyncio
async def test_a_temporal_job_runs_in_the_trace_that_submitted_it(monkeypatch):
    seen = {}

    async def run(client, branch_id, key):
        seen[key] = _trace_id()

    async def no_recovery(self):
        return 0

    monkeypatch.setattr(temporal_jobs, "run_job", run)
    monkeypatch.setattr(temporal_jobs.TemporalJobRunner, "recover", no_recovery)
    runner = temporal_jobs.TemporalJobRunner(None)
    await runner.start()
    with _tracer.start_as_current_span("process personal-index-requests") as span:
        runner.submit("b", "uploaded")
    runner.submit("b", "recovered")                  # no trace, like a job resumed at startup
    for _ in range(50):
        await asyncio.sleep(0.01)
        if len(seen) == 2:
            break
    assert seen == {"uploaded": span.get_span_context().trace_id, "recovered": 0}
    assert runner.contexts == {}
    await runner.stop()
