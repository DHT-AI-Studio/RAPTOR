"""/inference/infer, /infer_batch and /unload take a raw model_path -- without
an ownership check, anyone who can reach this service could run (or evict)
someone else's fine-tuned model just by guessing or borrowing its path.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from fastapi import HTTPException
from src.api.inference_api import _MODELS_ROOT, _require_owned_model_path


def test_accepts_a_path_inside_the_callers_own_branch_directory():
    owned = str(_MODELS_ROOT / "alice" / "some-model")
    assert _require_owned_model_path(owned, "alice") == owned


def test_rejects_another_branchs_model():
    other = str(_MODELS_ROOT / "bob" / "some-model")
    with pytest.raises(HTTPException) as exc:
        _require_owned_model_path(other, "alice")
    assert exc.value.status_code == 403


def test_rejects_path_traversal_into_another_branch():
    traversal = str(_MODELS_ROOT / "alice" / ".." / "bob" / "some-model")
    with pytest.raises(HTTPException) as exc:
        _require_owned_model_path(traversal, "alice")
    assert exc.value.status_code == 403


def test_rejects_a_path_entirely_outside_the_models_root():
    with pytest.raises(HTTPException) as exc:
        _require_owned_model_path("/etc/passwd", "alice")
    assert exc.value.status_code == 403


def test_a_branchs_own_prefix_match_is_not_enough():
    """"alice2" must not pass as owned by "alice" just because the string starts
    with it -- the check is path-segment containment, not a string prefix."""
    sibling = str(_MODELS_ROOT / "alice2" / "some-model")
    with pytest.raises(HTTPException) as exc:
        _require_owned_model_path(sibling, "alice")
    assert exc.value.status_code == 403
