"""
BF05-10: /metrics is no longer served on the public gateway port.

Live, GET :8012/metrics returned 200 with the Python version, memory, start
time and per-route traffic, unauthenticated. The gateway now only instruments
requests on the API app; the metrics are served by a separate listener on
GATEWAY_METRICS_PORT (default 9012), which docker-compose does not publish, so
only Prometheus on the raptor network can scrape it.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_metrics_not_public.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import logging
import socket
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml
from app import main
from app.core.config import Settings, get_settings
from app.main import app
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY, generate_latest

V = get_settings().api_version
client = TestClient(app)  # no `with`: lifespan (and so the metrics listener) does not start here
METRIC_MARKERS = ("python_info", "process_resident_memory_bytes", "process_start_time_seconds",
                  "http_requests_total")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _settings(**overrides) -> Settings:
    return get_settings().model_copy(update=overrides)


@pytest.mark.parametrize("path", ["/metrics", "/metrics/", f"/api/{V}/metrics", "/api/0.3/metrics",
                                  "/api/0.4/metrics"])
def test_public_app_does_not_serve_metrics(path):
    r = client.get(path)
    assert r.status_code in (401, 404), (path, r.status_code)
    assert not any(marker in r.text for marker in METRIC_MARKERS)


def test_no_metrics_route_and_not_in_openapi():
    assert "/metrics" not in {getattr(route, "path", None) for route in app.routes}
    assert "/metrics" not in app.openapi()["paths"]


def test_requests_are_still_instrumented():
    client.get("/health")
    exposition = generate_latest(REGISTRY).decode()
    assert 'handler="/health"' in exposition and "http_request" in exposition


def test_internal_listener_serves_metrics_and_stops_cleanly():
    port = _free_port()
    client.get("/health")
    server = main._start_metrics_server(_settings(metrics_port=port, metrics_bind="127.0.0.1"))
    assert server is not None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            body = resp.read().decode()
        assert resp.status == 200
        assert "process_start_time_seconds" in body and 'handler="/health"' in body
    finally:
        main._stop_metrics_server(server)
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2)


def test_port_zero_disables_the_listener():
    assert main._start_metrics_server(_settings(metrics_port=0)) is None
    main._stop_metrics_server(None)  # no-op


def test_busy_port_logs_a_warning_instead_of_failing_startup(caplog):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with caplog.at_level(logging.WARNING, logger="app.main"):
            assert main._start_metrics_server(_settings(metrics_port=port, metrics_bind="127.0.0.1")) is None
    assert "[metrics] could not listen" in caplog.text


def test_metrics_port_setting(monkeypatch):
    assert Settings.model_fields["metrics_port"].default == 9012
    monkeypatch.setenv("GATEWAY_METRICS_PORT", "9100")
    assert Settings(_env_file=None).metrics_port == 9100


# ── deployment wiring ───────────────────────────────────────────────────────

MODULES = Path(__file__).resolve().parents[3]


def test_compose_publishes_only_the_api_port():
    compose = yaml.safe_load((MODULES / "13-api-services" / "docker-compose.yml").read_text())
    ports = compose["services"]["api-gateway"]["ports"]
    assert ports == ["${GATEWAY_BIND_ADDR:-0.0.0.0}:${PORT_API_GATEWAY:-8012}:8012"]  # VIE01-436
    assert not any("9012" in str(p) for p in ports)


def test_prometheus_scrapes_the_internal_port():
    prom = MODULES / "14-monitoring" / "config" / "prometheus" / "prometheus.yml"
    if not prom.exists():
        pytest.skip("module 14 not present in this checkout")
    jobs = {job["job_name"]: job for job in yaml.safe_load(prom.read_text())["scrape_configs"]}
    gateway = jobs["raptor-api-gateway"]
    targets = [t for sc in gateway["static_configs"] for t in sc["targets"]]
    assert targets == [f"raptor-api-gateway:{Settings.model_fields['metrics_port'].default}"]
    assert gateway.get("metrics_path", "/metrics") == "/metrics"
