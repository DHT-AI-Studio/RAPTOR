"""TRACING_ENABLED: a server span per RPC from the first interceptor; health checks are not traced."""
from __future__ import annotations

import grpc
import pytest
import raptor_tracing
from conftest import authz_http_client, identity_http_client, make_token
from grpc_health.v1 import health_pb2, health_pb2_grpc
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from raptor.v1 import raptor_pb2, raptor_pb2_grpc
from raptor_tracing.instrumentation.grpc_server import server_interceptor
from server import build_server


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TRACING_ENABLED", raising=False)
    assert raptor_tracing.init_grpc_tracing("grpc-gateway") is None


@pytest.mark.asyncio
async def test_each_rpc_gets_a_server_span_and_health_checks_none():
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=raptor_tracing.server_rooted_sampler())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    server = build_server(identity_http_client=identity_http_client(), authz_http_client=authz_http_client(),
                          tracing_interceptor=server_interceptor(provider))
    port = server.add_insecure_port("localhost:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
            stub = raptor_pb2_grpc.RaptorServiceStub(channel)
            await stub.Ping(raptor_pb2.PingRequest(message="hi"), metadata=(("authorization", f"Bearer {make_token()}"),))
            with pytest.raises(grpc.aio.AioRpcError):
                await stub.Ping(raptor_pb2.PingRequest(message="hi"))
            await health_pb2_grpc.HealthStub(channel).Check(health_pb2.HealthCheckRequest(service=""))
    finally:
        await server.stop(grace=None)
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["/raptor.v1.RaptorService/Ping"] * 2
    assert all(s.kind == SpanKind.SERVER and s.parent is None for s in spans)
    assert [s.attributes["rpc.grpc.status_code"] for s in spans] == [grpc.StatusCode.OK.value[0],
                                                                     grpc.StatusCode.UNAUTHENTICATED.value[0]]
