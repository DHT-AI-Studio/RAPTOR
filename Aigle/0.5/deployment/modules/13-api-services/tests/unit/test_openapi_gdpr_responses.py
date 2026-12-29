"""BF05-25 / VIE01-450: the success responses of the GDPR routes in the OpenAPI document.

The response models in app/routers/gdpr.py list the top-level fields of Module 33's replies. The
tests below read Module 33's source to catch the two drifting apart: the mirrored models must have
the same field names, the dicts Module 33 builds the same keys, and the Module 33 routes the gateway
forwards to must still answer with those models.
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

import app.routers.gdpr as gdpr_module
import pytest
from app.core.config import get_settings
from app.main import app

V = get_settings().api_version
GDPR = f"/api/{V}/gdpr"
SPEC = app.openapi()
REF = "#/components/schemas/"

# Module 33 answers a large account's DSAR with 202 and a job to poll; the gateway keeps the status.
DSAR_REPLIES = {"200": "DSARReport", "202": "DSARPendingResponse"}

# route under /gdpr -> (documented model, or {2xx status: model}; the Module 33 route it forwards to:
# file under app/routers, method, path, response_model). No response_model: the route answers what a
# service returns (SERVICE_REPLIES) or a dict it builds (DICT_REPLIES).
ROUTES = {
    ("post", "/erasure"): ("ErasureSubmitResponse", "erasure.py", "post", "", "ErasureSubmitResponse"),
    ("post", "/erasure/{user_id}"): ("ErasureSubmitResponse", "erasure.py", "post", "", "ErasureSubmitResponse"),
    ("get", "/erasure/jobs/{job_id}"): ("ErasureJob", "erasure.py", "get", "/jobs/{job_id}", None),
    ("post", "/erasure/jobs/{job_id}/retry"): ("ErasureJob", "erasure.py", "post", "/jobs/{job_id}/retry", None),
    ("post", "/export"): ("ExportSubmitResponse", "export.py", "post", "", "ExportSubmitResponse"),
    ("post", "/export/{user_id}"): ("ExportSubmitResponse", "export.py", "post", "", "ExportSubmitResponse"),
    ("get", "/export/jobs/{job_id}"): ("ExportJob", "export.py", "get", "/jobs/{job_id}", None),
    ("get", "/retention/policy"):
        ("RetentionPolicyListResponse", "retention.py", "get", "/policy", "RetentionPolicyListResponse"),
    ("put", "/retention/policy"):
        ("RetentionPolicyListResponse", "retention.py", "put", "/policy", "RetentionPolicyListResponse"),
    ("get", "/retention/policy/dry-run"):
        ("RetentionDryRunResponse", "retention.py", "get", "/policy/dry-run", "RetentionDryRunResponse"),
    ("get", "/dsar"): (DSAR_REPLIES, "access.py", "get", "", None),
    ("get", "/dsar/{user_id}"): (DSAR_REPLIES, "access.py", "get", "", None),
    ("get", "/dsar/jobs/{job_id}"): ("DSARJob", "access.py", "get", "/jobs/{job_id}", None),
    ("get", "/consent"): ("ConsentResponse", "consent.py", "get", "/consent", "ConsentResponse"),
    ("put", "/consent/{purpose}"):
        ("ConsentUpdateResponse", "consent.py", "put", "/consent/{purpose}", "ConsentUpdateResponse"),
    ("get", "/audit-log"): ("GdprPage", "access.py", "get", "/audit-log", None),
    ("get", "/audit-log/my"): ("GdprPage", "access.py", "get", "/audit-log/my", None),
    ("get", "/jobs"): ("GdprPage", "jobs.py", "get", "", None),
    ("get", "/jobs/summary"): ("GdprJobsSummary", "jobs.py", "get", "/summary", None),
    ("post", "/rectify"): ("RectifyResponse", "rights.py", "post", "/rectify", "RectifyResponse"),
    ("post", "/restrict"): ("RestrictionStatus", "rights.py", "post", "/restrict", "RestrictionStatus"),
    ("post", "/restrict/lift"): ("RestrictionStatus", "rights.py", "post", "/restrict/lift", "RestrictionStatus"),
    ("post", "/object"): ("ObjectResponse", "rights.py", "post", "/object", "ObjectResponse"),
    ("post", "/admin/legal-hold"): ("LegalHold", "admin.py", "post", "/legal-hold", "LegalHold"),
    ("get", "/admin/legal-holds"): ("LegalHoldList", "admin.py", "get", "/legal-holds", "LegalHoldList"),
    ("get", "/processing-records"): ("ProcessingRecords", "records.py", "get", "", None),
    ("get", "/processing-records/ccpa"): ("CcpaProcessingRecords", "records.py", "get", "/ccpa", None),
}
ROUTE_IDS = [f"{m.upper()} {p}" for m, p in ROUTES]

# Added after the 2026-11-28 review this ticket comes from; their replies are not documented here.
NOT_IN_SCOPE = {
    ("get", "/{kind}/confirm/{token}"), ("post", "/{kind}/confirm/{token}"),
    ("post", "/authorized-agent"), ("get", "/authorized-agent/requests"),
    ("get", "/authorized-agent/requests/{request_id}"), ("get", "/admin/authorized-agents"),
    ("get", "/admin/authorized-agents/{request_id}/document"),
    ("post", "/admin/authorized-agents/{request_id}/approve"),
    ("post", "/admin/authorized-agents/{request_id}/reject"),
    ("post", "/ccpa/correct"), ("post", "/ccpa/limit-sensitive"), ("post", "/ccpa/opt-out-of-sale"),
    ("get", "/ccpa/privacy-rights"), ("get", "/admin/erasure/ledger"), ("post", "/admin/erasure/reapply"),
}


def _documented(method, path):
    model = ROUTES[(method, path)][0]
    return model if isinstance(model, dict) else {"200": model}


def test_every_gdpr_route_is_in_a_table():
    documented = {(method, path[len(GDPR):]) for path, item in SPEC["paths"].items()
                  if path.startswith(GDPR + "/") for method in item}
    assert documented == set(ROUTES) | NOT_IN_SCOPE


@pytest.mark.parametrize(("method", "path"), list(ROUTES), ids=ROUTE_IDS)
def test_the_success_response_is_documented(method, path):
    responses = SPEC["paths"][GDPR + path][method]["responses"]
    schemas = {code: responses[code]["content"]["application/json"]["schema"]
               for code in responses if code.startswith("2")}
    assert schemas == {code: {"$ref": REF + model} for code, model in _documented(method, path).items()}


def test_every_documented_model_has_its_fields():
    components = SPEC["components"]["schemas"]
    for name in {model for route in ROUTES for model in _documented(*route).values()}:
        assert components[name]["properties"], name


# ── drift guard: the models and Module 33 ────────────────────────────────────────

MODULE_33 = Path(__file__).resolve().parents[3] / "33-privacy-compliance-service"
needs_module_33 = pytest.mark.skipif(not MODULE_33.is_dir(), reason="Module 33's source is not next to this module")

# model of a dict Module 33 builds -> where: (file under app/routers, function returning the dict)
DICT_REPLIES = {
    "GdprPage": [("access.py", "list_access_log"), ("access.py", "my_access_log"), ("jobs.py", "list_jobs")],
    "GdprJobsSummary": [("jobs.py", "summary")],
    "ProcessingRecords": [("records.py", "_build_ropa")],
    "CcpaProcessingRecords": [("records.py", "_build_ccpa")],
}
# every other documented model mirrors the Module 33 model of the same name in app/models
MIRRORS = sorted({model for route in ROUTES for model in _documented(*route).values()} - set(DICT_REPLIES))

# what the routes with no response_model return: (file under app/services, method, its return annotation)
SERVICE_REPLIES = [
    ("erasure_orchestrator.py", "get_job", "ErasureJob | None"),  # GET /erasure/jobs/{job_id}
    ("erasure_orchestrator.py", "retry", "ErasureJob"),  # POST /erasure/jobs/{job_id}/retry
    ("export_orchestrator.py", "get_job", "ExportJob | None"),  # GET /export/jobs/{job_id}
    ("dsar_assembler.py", "request", "DSARReport | DSARPendingResponse"),  # GET /dsar
    ("dsar_assembler.py", "get_job", "DSARJob | None"),  # GET /dsar/jobs/{job_id}
]


def _source_fields(path: Path, class_name: str) -> set[str]:
    """Field names of a model class in `path`, with those of its bases defined in the same file."""
    classes = {node.name: node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.ClassDef)}
    node = classes[class_name]
    fields = set()
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in classes:
            fields |= _source_fields(path, base.id)
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id != "model_config":
            fields.add(item.target.id)
    return fields


def _function(path: Path, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    found = [node for node in ast.walk(ast.parse(path.read_text()))
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    assert len(found) == 1, f"{len(found)} functions named {name} in {path}"
    return found[0]


@needs_module_33
@pytest.mark.parametrize("name", MIRRORS)
def test_the_mirror_has_module_33s_fields(name):
    files = [path for path in sorted((MODULE_33 / "app/models").glob("*.py"))
             if f"class {name}(" in path.read_text()]
    assert len(files) == 1, f"{name} is defined in {len(files)} Module 33 model files"
    assert set(getattr(gdpr_module, name).model_fields) == _source_fields(files[0], name)


@needs_module_33
@pytest.mark.parametrize(("name", "file", "function"),
                         [(name, *source) for name, sources in DICT_REPLIES.items() for source in sources],
                         ids=[function for sources in DICT_REPLIES.values() for _, function in sources])
def test_the_model_has_the_keys_of_module_33s_dict(name, file, function):
    returned = [node.value for node in ast.walk(_function(MODULE_33 / "app/routers" / file, function))
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)]
    assert len(returned) == 1, f"{function} no longer returns one dict literal"
    assert set(getattr(gdpr_module, name).model_fields) == {getattr(key, "value", None) for key in returned[0].keys}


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


@needs_module_33
@pytest.mark.parametrize(("method", "path"), list(ROUTES), ids=ROUTE_IDS)
def test_module_33_still_answers_with_the_documented_model(method, path):
    _, file, upstream_method, upstream_path, model = ROUTES[(method, path)]
    routes = {(m, p): (rm, st) for m, p, rm, st in _route_decorators(MODULE_33 / "app/routers" / file)}
    assert routes.get((upstream_method, upstream_path)) == (model, None)


@needs_module_33
@pytest.mark.parametrize(("file", "method", "annotation"), SERVICE_REPLIES,
                         ids=[f"{file}:{method}" for file, method, _ in SERVICE_REPLIES])
def test_module_33s_service_still_returns_the_documented_model(file, method, annotation):
    assert ast.unparse(_function(MODULE_33 / "app/services" / file, method).returns) == annotation
