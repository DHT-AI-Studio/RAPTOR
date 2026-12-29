"""
Automated OpenAPI-schema completeness/regression test.

Guards against exactly the two failure modes this session found by hand:
  * a router mounted but every route inside it commented out (personal_db.py,
    pre-fix) — `include_router()` succeeds either way, so nothing trips on
    startup; only an assertion on the *paths* the schema actually contains
    catches it.
  * a proxy router that was simply never built at all (guardrail.py, pre-fix)
and one more a schema check catches for free: any path that leaked onto the
gateway under the wrong version prefix (`/api/v1/*`, an internal backend
convention — see benchmark_service_url — rather than the gateway's own
`/api/{api_version}/*`).

Run from the 13-api-services/ directory:
    python -m pytest test_openapi_completeness.py -v
"""
import ast
import collections
import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.core.config import get_settings
from app.core.openapi_bodies import model_schema
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)

_V = get_settings().api_version  # "0.5"

# One real, schema-visible path per router mounted in main.py — catches "the
# whole router is silently empty or missing" the way `include_router()`
# succeeding never would. media_sync.py is deliberately excluded: every one
# of its routes is declared `include_in_schema=False`, so it can never
# appear in the OpenAPI schema by design, not by bug.
REQUIRED_PATHS = {
    f"/api/{_V}/sso/login",
    f"/api/{_V}/search/hybrid",
    f"/api/{_V}/search/video_search",
    f"/api/{_V}/asset/fileupload_analysis",
    f"/api/{_V}/processing/cache/all",
    f"/api/{_V}/chat/completions",
    f"/api/{_V}/training/submit",
    f"/api/{_V}/benchmark/health",
    f"/api/{_V}/guardrail/policies",
    f"/api/{_V}/aiml/models/local",
    f"/api/{_V}/a2a/query",
    f"/api/{_V}/memory/store",
    f"/api/{_V}/search/people",
    f"/api/{_V}/identity/identities",
    f"/api/{_V}/identity/{{identity_id}}/mergeinto",
    f"/api/{_V}/inference/text/complete",
    f"/api/{_V}/audio/session/token",
    f"/api/{_V}/mcp",
}


def _schema_paths() -> set:
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    return set(resp.json()["paths"].keys())


def test_required_paths_present():
    """Every router mounted in main.py contributes at least one real,
    schema-visible route."""
    missing = REQUIRED_PATHS - _schema_paths()
    assert not missing, f"Missing from OpenAPI schema: {sorted(missing)}"


# test_personal_db_fully_active() removed: personal_db.py's entire router is
# now deliberately commented out (superseded by search.py/video_search.py
# calling module 25 directly under the old 0.3-style path names -- see that
# router's own "search" section comment), so there are no personal-db routes
# left to assert are active.


def test_guardrail_fully_active():
    """All 15 guardrail endpoints (13 unique paths — /policies and
    /policies/{policy_id} each carry two HTTP methods) present: module 23's
    "Guardrail Policies" and "Guardrail (system)" routes, nothing else."""
    expected = {
        f"/api/{_V}/guardrail/policies",
        f"/api/{_V}/guardrail/policies/active",
        f"/api/{_V}/guardrail/policies/template",
        f"/api/{_V}/guardrail/policies/upload",
        f"/api/{_V}/guardrail/policies/{{policy_id}}",
        f"/api/{_V}/guardrail/policies/{{policy_id}}/activate",
        f"/api/{_V}/guardrail/policies/{{policy_id}}/deactivate",
        f"/api/{_V}/guardrail/system/enable",
        f"/api/{_V}/guardrail/system/disable",
        f"/api/{_V}/guardrail/system/policy/enable",
        f"/api/{_V}/guardrail/system/policy/disable",
        f"/api/{_V}/guardrail/system/status",
        f"/api/{_V}/guardrail/{{policy_id}}",
    }
    missing = expected - _schema_paths()
    assert not missing, f"guardrail routes missing: {sorted(missing)}"


def test_no_public_v1_paths():
    """`/api/v1/*` is an internal backend convention (module 22's benchmark
    service — see benchmark_service_url in app/core/config.py), never a path
    the gateway itself should expose. Every gateway route is versioned as
    `/api/{api_version}/*` (legacy `/api/0.3/*` callers are rewritten to that
    by LegacyApiAliasMiddleware before routing ever sees them) — a bare
    `/api/v1/*` path on the schema would mean a router got mounted without
    the `f"/api/{_v}/..."` prefix convention every other router uses, or an
    internal backend path leaked through a proxy unstripped.
    """
    leaked = {p for p in _schema_paths() if p.startswith("/api/v1")}
    assert not leaked, f"Public /api/v1/* paths must not be exposed by the gateway: {sorted(leaked)}"


def test_non_default_api_version_has_no_stray_paths():
    """Every `/api/*` route follows GATEWAY_API_VERSION, not a hard-coded
    version (BF05-22: inference was mounted at a literal `/api/0.5/inference`).

    main.py reads the version once at import time and get_settings() is
    lru_cached, so the app is built in a fresh interpreter with a non-default
    version rather than by monkeypatching this process's already-imported app.
    """
    import json
    import subprocess

    module_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script = (
        "import json\n"
        "from app.main import app\n"
        "print(json.dumps(sorted(app.openapi()['paths'])))\n"
    )
    common = os.path.join(os.path.dirname(module_root), "common")  # raptor_tracing
    env = {**os.environ, "GATEWAY_API_VERSION": "9.9",
           "PYTHONPATH": os.pathsep.join(filter(None, [common, os.environ.get("PYTHONPATH")]))}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=module_root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    paths = json.loads(result.stdout.strip().splitlines()[-1])

    stray = [p for p in paths if p.startswith("/api/") and not p.startswith("/api/9.9/")]
    assert not stray, f"Paths not under the configured /api/9.9/ prefix: {stray}"
    assert "/api/9.9/inference/text/complete" in paths


# --- request bodies of routes that read their own body ----------------------------------------
# These routes take the raw Request (a proxy forwarding the body untouched, or a route whose
# guardrail dependency parses the body), so FastAPI had no body parameter to build a schema from
# and they showed up with no request model at all.

_JSON = "application/json"
_BODY_ROUTES = {
    # route: (content type, fields every request must carry)
    f"/api/{_V}/chat/chat": (_JSON, {"message"}),
    f"/api/{_V}/chat/completions": (_JSON, {"model", "messages"}),
    f"/api/{_V}/a2a/query": (_JSON, {"question"}),
    f"/api/{_V}/benchmark/schemas/upload": ("multipart/form-data", {"file"}),
    f"/api/{_V}/inference/text/translate": (_JSON, {"input", "options"}),
    f"/api/{_V}/inference/text/summarize": (_JSON, {"input"}),
    f"/api/{_V}/inference/text/complete": (_JSON, {"input"}),
    f"/api/{_V}/inference/text/complete/stream": (_JSON, {"input"}),
    f"/api/{_V}/inference/text/transform": (_JSON, {"input", "options"}),
    f"/api/{_V}/inference/text": (_JSON, {"task", "input"}),
    f"/api/{_V}/inference/models/default": (_JSON, {"task", "model"}),
}


def _request_body(path: str) -> dict:
    return client.get("/openapi.json").json()["paths"][path]["post"]["requestBody"]


@pytest.mark.parametrize("path", sorted(_BODY_ROUTES))
def test_body_route_documents_its_request_model(path):
    content_type, required = _BODY_ROUTES[path]
    body = _request_body(path)
    assert body["required"] is True
    schema = body["content"][content_type]["schema"]
    assert required <= set(schema["required"]), f"{path}: required is {schema['required']}"
    assert required <= set(schema["properties"])


@pytest.mark.parametrize("path", sorted(_BODY_ROUTES))
def test_body_route_schema_has_no_dangling_refs(path):
    """openapi_extra cannot add to components.schemas, so a schema that still carried a
    $ref/$defs would point at definitions the document does not contain."""
    content_type, _ = _BODY_ROUTES[path]
    dumped = json.dumps(_request_body(path)["content"][content_type]["schema"])
    assert "$ref" not in dumped and "$defs" not in dumped


def test_chat_completions_body_accepts_extra_fields():
    """Module 07 tolerates fields an OpenAI client sends beyond the documented ones."""
    schema = _request_body(f"/api/{_V}/chat/completions")["content"][_JSON]["schema"]
    assert schema.get("additionalProperties") is True


def test_chat_body_inlines_the_history_message_model():
    schema = _request_body(f"/api/{_V}/chat/chat")["content"][_JSON]["schema"]
    history = schema["properties"]["history"]["anyOf"][0]
    assert set(history["items"]["required"]) == {"role", "content"}


def test_text_routes_only_require_options_when_the_task_does():
    """translate and transform have a mandatory option; summarize and complete default them."""
    def options_required(task):
        return "options" in _request_body(f"/api/{_V}/inference/text/{task}")["content"][_JSON]["schema"]["required"]

    assert options_required("translate") and options_required("transform")
    assert not options_required("summarize") and not options_required("complete")


def test_text_dispatcher_lists_the_tasks():
    schema = _request_body(f"/api/{_V}/inference/text")["content"][_JSON]["schema"]
    assert set(schema["properties"]["task"]["enum"]) == {"translate", "summarize", "complete", "transform"}


def test_text_routes_keep_their_examples():
    for path in (f"/api/{_V}/inference/text/translate", f"/api/{_V}/inference/text"):
        assert "example" in _request_body(path)["content"][_JSON]


def test_model_schema_inlines_nested_definitions():
    class Inner(BaseModel):
        value: int

    class Outer(BaseModel):
        inner: Inner
        many: list[Inner]

    schema = model_schema(Outer)
    assert schema["properties"]["inner"]["properties"]["value"]["type"] == "integer"
    assert schema["properties"]["many"]["items"]["properties"]["value"]["type"] == "integer"
    assert "$defs" not in json.dumps(schema)


def test_model_schema_refuses_a_recursive_model():
    class Node(BaseModel):
        child: "Node | None" = None

    Node.model_rebuild()
    with pytest.raises(ValueError, match="recursive"):
        model_schema(Node)


# --- what a generated client needs (BF05-25 / VIE01-450) ----------------------------------------
# A client generated from this document (openapi-python-client) left a route out, with only a
# warning, in two cases: a request body with no schema, and two schemas with one title. These
# catch both without running a generator.

_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}


def test_every_request_body_has_a_schema():
    """A generator cannot type a body that has no schema, so it leaves the whole route out."""
    missing = [
        f"{method.upper()} {path} ({content_type})"
        for path, item in client.get("/openapi.json").json()["paths"].items()
        for method, operation in item.items() if method in _METHODS
        for content_type, media in operation.get("requestBody", {}).get("content", {}).items()
        if not media.get("schema")
    ]
    assert not missing, f"Request bodies with no schema: {missing}"


def test_no_two_schemas_share_a_title():
    """Generators name a model class after its schema's title. Two Pydantic models with one name get
    separate component keys (FastAPI prefixes their module path) but keep the same title, so a
    generated client keeps one of them and leaves out the routes that use the other."""
    titles = collections.Counter(
        schema.get("title", key)
        for key, schema in client.get("/openapi.json").json()["components"]["schemas"].items()
    )
    shared = sorted(title for title, count in titles.items() if count > 1)
    assert not shared, f"Schema titles used more than once: {shared}"


MODULE_35 = Path(__file__).resolve().parents[3] / "35-inference-service"


def _is_required(field: ast.AnnAssign) -> bool:
    """No default, or ``Field(...)``."""
    value = field.value
    if value is None:
        return True
    return (isinstance(value, ast.Call) and getattr(value.func, "id", None) == "Field"
            and bool(value.args) and isinstance(value.args[0], ast.Constant) and value.args[0].value is ...)


@pytest.mark.skipif(not (MODULE_35 / "app" / "schemas.py").is_file(),
                    reason="Module 35's source is not in this checkout")
def test_set_default_body_matches_module_35():
    """The gateway forwards this body untouched, so its schema has to say what Module 35's
    SetDefaultRequest accepts: the same fields, the same required ones, the tasks in DEFAULT_TASKS."""
    schemas = ast.parse((MODULE_35 / "app" / "schemas.py").read_text())
    (model,) = [node for node in schemas.body
                if isinstance(node, ast.ClassDef) and node.name == "SetDefaultRequest"]
    fields = {node.target.id: _is_required(node) for node in model.body if isinstance(node, ast.AnnAssign)}
    config = ast.parse((MODULE_35 / "app" / "config.py").read_text())
    (tasks,) = [ast.literal_eval(node.value) for node in config.body
                if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["DEFAULT_TASKS"]]

    schema = _request_body(f"/api/{_V}/inference/models/default")["content"][_JSON]["schema"]
    assert set(schema["properties"]) == set(fields)
    assert set(schema["required"]) == {name for name, required in fields.items() if required}
    assert set(schema["properties"]["task"]["enum"]) == set(tasks)
