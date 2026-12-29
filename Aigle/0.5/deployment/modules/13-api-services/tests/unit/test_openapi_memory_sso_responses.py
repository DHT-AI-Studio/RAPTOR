"""BF05-25 / VIE01-450: the success responses of the SSO and memory routes in the OpenAPI document.

The memory response models in app/routers/memory.py mirror Module 26's. The tests below read
Module 26's source to catch the two drifting apart: the mirrored classes must have the same field
names, and the Module 26 routes the gateway forwards to must still answer with those models and
status codes. The last tests check that documenting the replies changed nothing about them: they
are still passed on exactly as Module 26 / Module 06 sent them.
"""
import ast
import os
import sys
from pathlib import Path

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import app.routers.memory as memory_module
import httpx
import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from app.routers import sso
from fastapi.testclient import TestClient

V = get_settings().api_version
SPEC = app.openapi()
REF = "#/components/schemas/"

# (method, path) -> (the one documented 2xx status, the model it documents; [Model] = array of it,
# None = no content)
EXPECTED = {
    ("post", f"/api/{V}/sso/login"): ("200", "LoginResponse"),
    ("post", f"/api/{V}/sso/logout"): ("200", "LogoutResponse"),
    ("post", f"/api/{V}/memory/compact/evaluate"): ("200", "CompactEvaluation"),
    ("get", f"/api/{V}/memory/sessions/{{session_id}}/summaries"): ("200", ["SummaryFrame"]),
    ("post", f"/api/{V}/memory/multimedia/search"): ("200", ["MediaSearchHit"]),
    ("delete", f"/api/{V}/memory"): ("204", None),
    ("post", f"/api/{V}/memory/store"): ("201", "FactAddResponse"),
    ("get", f"/api/{V}/memory/retrieve"): ("200", "GlobalSearchResponse"),
    ("get", f"/api/{V}/memory/timeline"): ("200", "TimelineResponse"),
    ("post", f"/api/{V}/memory/compact"): ("200", "CompactResponse"),
    ("post", f"/api/{V}/memory/archive"): ("201", "TurnAppendResponse"),
}


@pytest.mark.parametrize(("method", "path"), list(EXPECTED), ids=[f"{m.upper()} {p}" for m, p in EXPECTED])
def test_the_success_response_is_documented(method, path):
    status, model = EXPECTED[(method, path)]
    responses = SPEC["paths"][path][method]["responses"]
    assert sorted(code for code in responses if code.startswith("2")) == [status]
    content = responses[status].get("content")
    if model is None:
        assert not content
        return
    schema = content["application/json"]["schema"]
    if isinstance(model, list):
        assert schema["type"] == "array"
        assert schema["items"] == {"$ref": REF + model[0]}
    else:
        assert schema == {"$ref": REF + model}


def test_every_documented_model_has_its_fields():
    names = {m if isinstance(m, str) else m[0] for _, m in EXPECTED.values() if m}
    components = SPEC["components"]["schemas"]
    for name in names:
        assert components[name]["properties"], name


# ── drift guard: the mirrors and Module 26 ───────────────────────────────────────

MODULE_26 = Path(__file__).resolve().parents[3] / "26-memory-service"
needs_module_26 = pytest.mark.skipif(not MODULE_26.is_dir(), reason="Module 26's source is not next to this module")

# mirrored class -> Module 26 file that defines it
MIRRORS = {
    "CompactEvaluation": "app/models/memory.py",
    "CompactResponse": "app/models/memory.py",
    "SummaryFrame": "app/models/memory.py",
    "MediaSearchHit": "app/services/multimedia_memory.py",
    "FactAddResponse": "app/services/long_term_memory.py",
    "TurnAppendResponse": "app/services/session_memory.py",
    "TimelineEntry": "app/services/session_memory.py",
    "TimelineResponse": "app/services/session_memory.py",
    "SessionScopeHit": "app/routers/search.py",
    "LongTermScopeHit": "app/routers/search.py",
    "MultimediaScopeHit": "app/routers/search.py",
    "GlobalSearchResponse": "app/routers/search.py",
}

# Module 26 route each gateway route forwards to: (file, method, path, response_model, status_code)
UPSTREAM_ROUTES = [
    ("app/routers/compact.py", "post", "/compact/evaluate", "CompactEvaluation", None),
    ("app/routers/compact.py", "get", "/sessions/{session_id}/summaries", "list[SummaryFrame]", None),
    ("app/routers/compact.py", "post", "/sessions/{session_id}/compact", "CompactResponse", None),
    ("app/routers/multimedia.py", "post", "/search", "list[MediaSearchHit]", None),
    ("app/routers/users.py", "post", "/facts", "FactAddResponse", 201),
    ("app/routers/search.py", "post", "/search", "GlobalSearchResponse", None),
    ("app/routers/management.py", "get", "/timeline", "TimelineResponse", None),
    ("app/routers/management.py", "delete", "", None, 204),
    ("app/routers/sessions.py", "post", "/{session_id}/turns", "TurnAppendResponse", 201),
]


def _is_computed_field(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return getattr(target, "id", getattr(target, "attr", None)) == "computed_field"


def _source_fields(path: Path, class_name: str) -> set[str]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            fields = set()
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id != "model_config":
                        fields.add(item.target.id)
                elif isinstance(item, ast.FunctionDef) and any(map(_is_computed_field, item.decorator_list)):
                    fields.add(item.name)
            return fields
    raise AssertionError(f"{class_name} is no longer defined in {path}")


@needs_module_26
@pytest.mark.parametrize("name", sorted(MIRRORS))
def test_the_mirror_has_module_26s_fields(name):
    assert set(getattr(memory_module, name).model_fields) == _source_fields(MODULE_26 / MIRRORS[name], name)


def _route_decorators(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)):
                continue
            if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
                continue
            keywords = {k.arg: k.value for k in decorator.keywords}
            model = keywords.get("response_model")
            status = keywords.get("status_code")
            yield (decorator.func.attr, decorator.args[0].value,
                   ast.unparse(model) if model is not None else None,
                   status.value if isinstance(status, ast.Constant) else None)


@needs_module_26
@pytest.mark.parametrize(("file", "method", "path", "model", "status"), UPSTREAM_ROUTES,
                         ids=[f"{r[1].upper()} {r[2] or '/'}" for r in UPSTREAM_ROUTES])
def test_module_26_still_answers_with_the_documented_model(file, method, path, model, status):
    routes = {(m, p): (rm, st) for m, p, rm, st in _route_decorators(MODULE_26 / file)}
    assert routes.get((method, path)) == (model, status)


# ── documenting the replies changed nothing about them ──────────────────────────

class _FakeModule26:
    """Stands in for httpx.AsyncClient inside memory.py: answers every request with one reply."""

    reply: httpx.Response

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def request(self, method, url, **kwargs):
        return _FakeModule26.reply


@pytest.fixture
def memory_client(monkeypatch):
    async def user():
        return {"sub": "u-1"}

    monkeypatch.setitem(app.dependency_overrides, get_current_user, user)
    monkeypatch.setattr(memory_module.httpx, "AsyncClient", _FakeModule26)
    return TestClient(app, raise_server_exceptions=False)


def test_a_stored_fact_comes_back_exactly_as_module_26_sent_it(memory_client):
    body = {"frame_id": "f1", "frame_type": "fact", "timestamp": 1.0, "status": "created", "not_in_the_model": 1}
    _FakeModule26.reply = httpx.Response(201, json=body)
    r = memory_client.post(f"/api/{V}/memory/store", json={"text": "x"}, headers={"Authorization": "Bearer t"})
    assert (r.status_code, r.json()) == (201, body)


@pytest.mark.parametrize("upstream", [200, 204, 404])
def test_delete_keeps_module_26s_status(memory_client, upstream):
    _FakeModule26.reply = httpx.Response(upstream, json={"detail": "x"}) if upstream == 404 else httpx.Response(upstream)
    r = memory_client.delete(f"/api/{V}/memory", headers={"Authorization": "Bearer t"})
    assert r.status_code == upstream


@pytest.mark.parametrize(
    ("module_06_reply", "expected"),
    [
        ("tok", {"access_token": "tok", "token_type": "bearer"}),
        ({"access_token": "tok", "token_type": "bearer", "expires_in": 300},
         {"access_token": "tok", "token_type": "bearer", "expires_in": 300}),
    ],
    ids=["token-string", "token-object-with-extra-field"],
)
def test_the_login_reply_is_not_filtered_by_its_documented_model(monkeypatch, module_06_reply, expected):
    async def module_06(url, data):
        return httpx.Response(200, json=module_06_reply)

    monkeypatch.setattr(sso, "_post_login", module_06)
    monkeypatch.setattr(app.state, "redis_client", None, raising=False)
    r = TestClient(app).post(f"/api/{V}/sso/login", data={"username": "a", "password": "b"})
    assert (r.status_code, r.json()) == (200, expected)
