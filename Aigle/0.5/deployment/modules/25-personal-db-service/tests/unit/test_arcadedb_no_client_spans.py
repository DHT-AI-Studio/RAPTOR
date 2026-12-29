import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

utils = pytest.importorskip("opentelemetry.instrumentation.utils")
if not hasattr(utils, "suppress_http_instrumentation"):
    pytest.skip("opentelemetry-instrumentation too old for suppress_http_instrumentation", allow_module_level=True)
from app.services import arcadedb_client as ac
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


class _Handler(BaseHTTPRequestHandler):
    def _ok(self):
        body = json.dumps({"result": ["user_x"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._ok()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._ok()

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    inst = HTTPXClientInstrumentor()
    inst.instrument(tracer_provider=tp)
    yield exporter
    inst.uninstrument()


async def test_arcadedb_requests_make_no_client_spans(server, spans, monkeypatch):
    monkeypatch.setattr(ac.settings, "arcadedb_url", server)
    await ac.close_arcadedb_pool()
    db = ac.ArcadeDBClient()
    assert await db.list_databases() == ["user_x"]
    await db.query("user_x", "select 1")
    await db.command("user_x", "insert into X set a = 1")
    await ac.close_arcadedb_pool()
    assert spans.get_finished_spans() == ()


async def test_other_httpx_calls_are_still_traced(server, spans):
    async with httpx.AsyncClient() as c:
        await c.get(server)
    assert len(spans.get_finished_spans()) == 1


async def test_enclosing_span_gets_call_count_and_time(server, spans, monkeypatch):
    monkeypatch.setattr(ac.settings, "arcadedb_url", server)
    await ac.close_arcadedb_pool()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(spans))
    db = ac.ArcadeDBClient()
    with tp.get_tracer("t").start_as_current_span("step"):
        await db.list_databases()
        await db.query("user_x", "select 1")
        await db.command("user_x", "insert into X set a = 1")
    await ac.close_arcadedb_pool()
    (step,) = spans.get_finished_spans()
    assert step.name == "step"
    assert step.attributes["arcadedb.calls"] == 3
    assert step.attributes["arcadedb.ms"] > 0
