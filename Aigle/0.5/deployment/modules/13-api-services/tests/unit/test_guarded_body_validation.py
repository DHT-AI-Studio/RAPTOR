"""/a2a/query and /chat/chat validate their body in a dependency; a bad body must still say which field."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from fastapi.testclient import TestClient

BASE = f"/api/{get_settings().api_version}"
client = TestClient(app)


@pytest.fixture(autouse=True)
def _signed_in():
    previous = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = lambda: {"sub": "u1"}
    yield
    if previous is None:
        app.dependency_overrides.pop(get_current_user, None)
    else:
        app.dependency_overrides[get_current_user] = previous


@pytest.mark.parametrize("path, body, field", [
    ("/a2a/query", {"query": "secret-question"}, "question"),
    ("/chat/chat", {"text": "secret-question"}, "message"),
])
def test_bad_body_names_the_field(path, body, field):
    r = client.post(BASE + path, json=body)
    assert r.status_code == 422
    doc = r.json()
    assert doc["type"] == "urn:raptor:error:validation_error"
    assert ["body", field] in [e["loc"] for e in doc["errors"]]
    assert "secret-question" not in r.text
