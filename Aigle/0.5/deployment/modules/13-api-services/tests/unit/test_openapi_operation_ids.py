"""BF05-21: every operation in the gateway's OpenAPI schema needs its own operationId --
Swagger and client generators break on duplicates. CI runs this file whenever Module 13
changes, so a new route that repeats an id fails the build.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_openapi_operation_ids.py -v
"""
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings
from app.main import app

_METHODS = {"get", "post", "put", "delete", "patch", "head", "options", "trace"}


def _operations(schema):
    for path, item in schema["paths"].items():
        for method, op in item.items():
            if method in _METHODS:
                yield path, method, op


def test_operation_ids_are_unique():
    app.openapi_schema = None  # build fresh, not a copy cached by an earlier test
    ids = [op["operationId"] for _, _, op in _operations(app.openapi())]
    duplicates = {i: n for i, n in Counter(ids).items() if n > 1}
    assert not duplicates, f"duplicate operationIds: {duplicates}"


def test_docagent_proxy_has_one_id_per_method():
    app.openapi_schema = None
    path = f"/api/{get_settings().api_version}/docagent/{{path}}"
    item = app.openapi()["paths"][path]
    assert {m: op["operationId"] for m, op in item.items() if m in _METHODS} == {
        m: f"docagent_proxy_{m}" for m in ("get", "post", "put", "delete", "patch")
    }
