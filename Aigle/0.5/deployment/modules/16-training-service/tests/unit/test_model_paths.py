"""GET /training/outputs (list_branch_models) is how a user finds their own
trained models once the Redis job record has expired -- it reads straight
from disk, scoped to the caller's own branch.
"""
from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from src.core.model_paths import MODELS_ROOT, list_branch_models


@pytest.fixture
def branch_dir():
    root = MODELS_ROOT / "test-list-branch-models"
    root.mkdir(parents=True, exist_ok=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _touch_config(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")


def test_empty_branch_returns_no_models():
    assert list_branch_models("no-such-branch-at-all") == []


def test_flat_model_dir_is_listed(branch_dir):
    _touch_config(branch_dir / "my-model")
    models = list_branch_models(branch_dir.name)
    assert models == [{"name": "my-model", "path": str(branch_dir / "my-model")}]


def test_nested_org_model_dir_is_listed(branch_dir):
    _touch_config(branch_dir / "Qwen" / "Qwen2.5-0.5B-Instruct_exp_job123")
    models = list_branch_models(branch_dir.name)
    assert models == [{
        "name": "Qwen/Qwen2.5-0.5B-Instruct_exp_job123",
        "path": str(branch_dir / "Qwen" / "Qwen2.5-0.5B-Instruct_exp_job123"),
    }]


def test_a_non_model_directory_with_no_model_children_is_not_listed(branch_dir):
    """The exact shape that made Module 07's own GET /models/local misreport a
    branch_id folder as a model: an intermediate directory with nothing
    model-shaped inside it must not be reported as a model itself."""
    (branch_dir / "just-a-folder" / "not-a-model").mkdir(parents=True)
    assert list_branch_models(branch_dir.name) == []


def test_only_one_branchs_models_are_listed(branch_dir):
    other = MODELS_ROOT / "test-list-branch-models-other"
    try:
        _touch_config(branch_dir / "mine")
        _touch_config(other / "theirs")
        assert [m["name"] for m in list_branch_models(branch_dir.name)] == ["mine"]
        assert [m["name"] for m in list_branch_models(other.name)] == ["theirs"]
    finally:
        shutil.rmtree(other, ignore_errors=True)
