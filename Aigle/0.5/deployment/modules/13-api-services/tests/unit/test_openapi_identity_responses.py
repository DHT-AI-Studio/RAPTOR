"""BF05-25 / VIE01-450: the success responses of the identity routes in the OpenAPI document.

The response models in app/routers/identity.py mirror Module 25's app/models/identity.py, plus what
the gateway adds to Module 25's reply: a presigned image_url next to each image, and the face check
(`photo`) of POST profile-image. The tests below read Module 25's source to catch the two drifting
apart, and check that documenting the replies changed nothing about them: they are still Module
25's replies as it sent them, with the status codes the document lists.
"""
import ast
import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import app.routers.identity as identity_module
import httpx
import pytest
from app.api.dependencies import get_current_user, get_http_client, get_storage_service
from app.core.config import get_settings
from app.main import app
from app.routers.search import get_personal_db_service
from app.services.consent_check import get_consent_check
from fastapi.testclient import TestClient
from pydantic import BaseModel

V = get_settings().api_version
IDENTITY = f"/api/{V}/identity"
SPEC = app.openapi()
REF = "#/components/schemas/"

# route under /identity, which is the same path under Module 25's /personal/identity ->
# (documented status, documented model, Module 25's response_model, Module 25's status_code)
ROUTES = {
    ("get", "/identities"): ("200", "IdentityList", "IdentityList", None),
    # Module 25 answers 201 when it creates the person; the gateway answers 200 either way.
    ("post", "/upload"): ("200", "IdentityOut", "IdentityOut", None),
    ("get", "/file/{version_id}/pending-persons"): ("200", "PendingPersons", "PendingPersons", None),
    ("post", "/file/{version_id}/pending-person"): ("201", "PendingPersonOut", "PendingPersonOut", 201),
    ("post", "/merge/{merge_id}/undo"): ("200", "HistoryReplay", "HistoryReplay", None),
    ("post", "/merge/{merge_id}/redo"): ("200", "HistoryReplay", "HistoryReplay", None),
    ("get", "/{identity_id}"): ("200", "IdentityOut", "IdentityOut", None),
    ("patch", "/{identity_id}"): ("200", "IdentityOut", "IdentityOut", None),
    ("delete", "/{identity_id}"): ("200", "DeleteIdentityResult", "DeleteIdentityResult", None),
    ("post", "/{identity_id}/bind/trace"): ("200", "BindResult", "BindResult", None),
    ("post", "/{identity_id}/bind/group"): ("200", "BindGroupResult", "BindGroupResult", None),
    ("post", "/{identity_id}/unbind"): ("200", "BindResult", "BindResult", None),
    ("get", "/{identity_id}/traces"): ("200", "IdentityTraces", "IdentityTraces", None),
    ("post", "/{identity_id}/mergeinto"): ("200", "MergeResult", "MergeResult", None),
    ("post", "/{identity_id}/profile-image"): ("200", "ProfileImageResult", "IdentityOut", None),
    ("get", "/{identity_id}/profile-image"): ("200", "FaceImage", "FaceImage", None),
}
ROUTE_IDS = [f"{m.upper()} {p}" for m, p in ROUTES]


def test_every_identity_route_is_in_the_table():
    documented = {(method, path[len(IDENTITY):]) for path, item in SPEC["paths"].items()
                  if path.startswith(IDENTITY + "/") for method in item}
    assert documented == set(ROUTES)


@pytest.mark.parametrize(("method", "path"), list(ROUTES), ids=ROUTE_IDS)
def test_the_success_response_is_documented(method, path):
    status, model, _, _ = ROUTES[(method, path)]
    responses = SPEC["paths"][IDENTITY + path][method]["responses"]
    assert sorted(code for code in responses if code.startswith("2")) == [status]
    assert responses[status]["content"]["application/json"]["schema"] == {"$ref": REF + model}


def test_every_documented_model_has_its_fields():
    components = SPEC["components"]["schemas"]
    for name in {model for _, model, _, _ in ROUTES.values()} | {"TraceOut", "GroupOut", "PhotoCheck"}:
        assert components[name]["properties"], name


# ── drift guard: the mirrors and Module 25 ───────────────────────────────────────

MODULE_25 = Path(__file__).resolve().parents[3] / "25-personal-db-service"
needs_module_25 = pytest.mark.skipif(not MODULE_25.is_dir(), reason="Module 25's source is not next to this module")

# gateway model -> the Module 25 model it describes, where the names differ
DESCRIBES = {"ProfileImageResult": "IdentityOut"}
# fields this gateway adds to Module 25's reply
ADDED = {"FaceImage": {"image_url"}, "ProfileImageResult": {"photo"}}
# not from Module 25: set_profile_image builds it from Module 11's reply (checked further down)
GATEWAY_ONLY = {"PhotoCheck"}

MIRRORS = sorted(
    name for name, value in vars(identity_module).items()
    if isinstance(value, type) and issubclass(value, BaseModel) and value.__module__ == identity_module.__name__
    and name not in GATEWAY_ONLY
)


def _source_fields(path: Path, class_name: str) -> set[str]:
    """Field names of a model class in `path`, with those of its bases defined in the same file."""
    classes = {node.name: node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.ClassDef)}
    assert class_name in classes, f"{class_name} is no longer defined in {path}"
    node = classes[class_name]
    fields = set()
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in classes:
            fields |= _source_fields(path, base.id)
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id != "model_config":
            fields.add(item.target.id)
    return fields


@needs_module_25
@pytest.mark.parametrize("name", MIRRORS)
def test_the_mirror_has_module_25s_fields(name):
    module_25 = _source_fields(MODULE_25 / "app/models/identity.py", DESCRIBES.get(name, name))
    assert set(getattr(identity_module, name).model_fields) == module_25 | ADDED.get(name, set())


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


@needs_module_25
@pytest.mark.parametrize(("method", "path"), list(ROUTES), ids=ROUTE_IDS)
def test_module_25_still_answers_with_the_documented_model(method, path):
    _, _, model, status = ROUTES[(method, path)]
    routes = {(m, p): (rm, st) for m, p, rm, st in _route_decorators(MODULE_25 / "app/routers/identity.py")}
    assert routes.get((method, path)) == (model, status)


# ── documenting the replies changed nothing about them ──────────────────────────

client = TestClient(app)

REPLY = {
    "identity_id": "p1",
    "name": "Ann",
    "avatar": {"face_id": "f1", "kind": "seed", "image_path": "identity/p1.jpg", "image_version_id": "c1"},
    "not_in_the_model": 1,
}
# REPLY as the gateway passes it on: Module 25's reply, with the image URL added
PASSED_ON = copy.deepcopy(REPLY)
PASSED_ON["avatar"]["image_url"] = "https://signed/identity/p1.jpg"


class _Module25:
    """Stands in for PersonalDBService: answers every identity call with REPLY."""

    async def ensure_database(self, user_id):
        pass

    async def identity(self, method, path, user_id, json=None, params=None):
        return copy.deepcopy(REPLY)


class _Storage:
    async def get_presign_urls_batch(self, keys, user):
        return {key: f"https://signed/{key[0]}" for key in keys}

    async def upload_identity_photo(self, identity_id, filename, data, content_type, user):
        return {"image_path": "identity/p1.jpg", "image_version_id": "c1"}


@pytest.fixture
def module_25(monkeypatch):
    overrides = {
        get_current_user: lambda: {"sub": "u-1"},
        get_personal_db_service: lambda: _Module25(),
        get_storage_service: lambda: _Storage(),
    }
    for dependency, value in overrides.items():
        monkeypatch.setitem(app.dependency_overrides, dependency, value)


PASSED_THROUGH = [route for route in ROUTES if route != ("post", "/{identity_id}/profile-image")]


@pytest.mark.parametrize(("method", "path"), PASSED_THROUGH, ids=[f"{m.upper()} {p}" for m, p in PASSED_THROUGH])
def test_the_reply_is_module_25s_with_the_documented_status(module_25, method, path):
    url = IDENTITY + path.format(identity_id="p1", version_id="v1", merge_id="m1")
    r = client.request(method.upper(), url, json={"name": "Ann"} if method in ("post", "patch") else None)
    assert (str(r.status_code), r.json()) == (ROUTES[(method, path)][0], PASSED_ON)


class _Consent:
    async def require(self, user_id, purpose):
        pass


class _FaceEmbedder:
    """Module 11's POST /embed-face, behind the gateway's shared httpx client."""

    async def post(self, url, files=None, timeout=None):
        return httpx.Response(200, json={"embedding": [0.1], "bbox": [0, 0, 1, 1], "confidence": 0.9, "face_count": 2})


def test_set_profile_image_answers_the_person_and_the_documented_face_check(module_25, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_consent_check, lambda: _Consent())
    monkeypatch.setitem(app.dependency_overrides, get_http_client, lambda: _FaceEmbedder())
    r = client.post(f"{IDENTITY}/p1/profile-image", files={"photo": ("me.jpg", b"\xff\xd8 a photo", "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    photo = body.pop("photo")
    assert photo == {"face_count": 2, "confidence": 0.9}
    assert set(photo) == set(identity_module.PhotoCheck.model_fields)
    assert body == PASSED_ON
