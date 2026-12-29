"""Where Module 16 saves finished training output, and how to list it.

tmp/training_outputs/{branch_id}/... -- deliberately a sibling of Module 07's
own shared models_tmp_root (tmp/models), not inside it. See LightningTrainer
and inference_api.py for why: Module 07's pool is meant to be shared
platform-wide with no owner concept, so a trained model stays here, private
to its branch, until someone explicitly promotes it into that shared pool.
"""
from __future__ import annotations

from pathlib import Path

MODELS_ROOT = Path("tmp/training_outputs").resolve()

# Same markers Module 07's own _scan_local_models/_is_model_dir use, so a
# directory either service would call "a model" is the same directory here.
_MODEL_MARKERS = ("config.json", "model_index.json", "params.json", "adapter_config.json")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt", ".onnx")


def _is_model_dir(path: Path) -> bool:
    """Directory contains an HF/diffusers config or a weight file directly --
    one level only, not recursive."""
    try:
        names = [p.name for p in path.iterdir()]
    except OSError:
        return False
    return any(n in _MODEL_MARKERS for n in names) or any(n.endswith(_WEIGHT_SUFFIXES) for n in names)


def list_branch_models(branch_id: str) -> list[dict[str, str]]:
    """Every model directory under this branch's own MODELS_ROOT/{branch_id}/,
    scanned directly from disk -- independent of the Redis job records
    GET /training/list relies on, which expire after job_ttl. Mirrors Module
    07's own GET /models/local layout handling (flat <name>/ and nested
    <org>/<model>/), scoped to just this one branch's subtree. Each entry's
    `path` is directly usable as /inference/infer's model_path.
    """
    root = MODELS_ROOT / branch_id
    if not root.is_dir():
        return []
    models: list[dict[str, str]] = []
    for item in sorted(root.iterdir()):
        if not item.is_dir() or item.name.startswith("."):
            continue
        if _is_model_dir(item):
            models.append({"name": item.name, "path": str(item)})
            continue
        try:
            children = sorted(item.iterdir())
        except OSError:
            continue
        nested = [
            {"name": f"{item.name}/{child.name}", "path": str(child)}
            for child in children
            if not child.name.startswith(".") and child.is_dir() and _is_model_dir(child)
        ]
        models.extend(nested)
    return models
