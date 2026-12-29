"""OpenAPI request bodies for routes that read their own body.

A route that takes the raw ``Request`` (a proxy that forwards the body untouched, or a route whose
input guardrail dependency parses the body itself) declares no body parameter, so FastAPI has
nothing to put in the generated schema and the route shows up with no request model at all. These
helpers build the ``openapi_extra`` for such a route. They only describe the body: nothing here
validates or changes how a request is handled.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

_DEFS_PREFIX = "#/$defs/"


def _inline_defs(node: Any, defs: dict[str, Any], seen: tuple[str, ...] = ()) -> Any:
    """Replace every local ``$ref`` with the definition it points at.

    ``openapi_extra`` cannot add entries to ``components.schemas``, so a schema that kept its
    ``$defs`` would point at definitions the document does not contain.
    """
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(_DEFS_PREFIX):
            name = ref[len(_DEFS_PREFIX):]
            if name in seen:
                raise ValueError(f"recursive schema {name!r} cannot be inlined")
            return _inline_defs(defs[name], defs, (*seen, name))
        return {key: _inline_defs(value, defs, seen) for key, value in node.items()}
    if isinstance(node, list):
        return [_inline_defs(item, defs, seen) for item in node]
    return node


def model_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema of *model* with its nested definitions inlined."""
    schema = model.model_json_schema(ref_template=_DEFS_PREFIX + "{model}")
    defs = schema.pop("$defs", {})
    return _inline_defs(schema, defs)


def json_request_body(schema: type[BaseModel] | dict[str, Any], *, example: Any = None) -> dict[str, Any]:
    """``openapi_extra`` describing a required ``application/json`` body."""
    body_schema = model_schema(schema) if isinstance(schema, type) else schema
    content: dict[str, Any] = {"schema": body_schema}
    if example is not None:
        content["example"] = example
    return {"requestBody": {"required": True, "content": {"application/json": content}}}


def multipart_request_body(required: list[str], properties: dict[str, Any]) -> dict[str, Any]:
    """``openapi_extra`` describing a required ``multipart/form-data`` body."""
    schema = {"type": "object", "required": required, "properties": properties}
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": schema}}}}
