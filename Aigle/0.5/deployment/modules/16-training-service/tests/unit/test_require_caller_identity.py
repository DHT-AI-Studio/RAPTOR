"""This service has no JWT/session verification of its own -- require_caller_identity
is what stops X-Branch-ID from being just an unverified claim anyone on the internal
network could send: it's only trusted when paired with the shared X-Internal-Token.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from fastapi import HTTPException
from src.api.training_api import require_caller_identity
from src.config import settings


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setattr(settings, "training_internal_token", "the-shared-secret")


def test_correct_token_and_branch_id_is_accepted():
    assert require_caller_identity("the-shared-secret", "alice") == "alice"


def test_missing_token_is_rejected():
    with pytest.raises(HTTPException) as exc:
        require_caller_identity(None, "alice")
    assert exc.value.status_code == 401


def test_wrong_token_is_rejected():
    with pytest.raises(HTTPException) as exc:
        require_caller_identity("not-the-secret", "alice")
    assert exc.value.status_code == 401


def test_missing_branch_id_is_rejected_even_with_the_right_token():
    with pytest.raises(HTTPException) as exc:
        require_caller_identity("the-shared-secret", None)
    assert exc.value.status_code == 400


def test_unconfigured_token_rejects_every_call_rather_than_trusting_it(monkeypatch):
    monkeypatch.setattr(settings, "training_internal_token", "")
    with pytest.raises(HTTPException) as exc:
        require_caller_identity("anything", "alice")
    assert exc.value.status_code == 401
