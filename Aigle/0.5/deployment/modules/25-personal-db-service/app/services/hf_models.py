"""Load a Hugging Face model from the local cache first, so a restart makes no Hub round trips."""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("personal_db.hf_models")

# transformers otherwise polls the Hub for a safetensors conversion PR on every .bin load, and never uses the result
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")


def load_cached_first(factory: Callable[..., Any], name: str, **kwargs: Any) -> Any:
    try:
        return factory(name, local_files_only=True, **kwargs)
    except OSError as exc:
        logger.info("[hf] %s not in the local cache (%s); downloading", name, str(exc)[:120])
    return factory(name, **kwargs)
