from __future__ import annotations

import json
from urllib.parse import quote, unquote

from app.tools import get_client
from mcp.server.fastmcp import FastMCP

CAPABILITIES_TEXT = """\
# Raptor 0.4 — Platform Pipelines

## VideoRAG
Processes video assets end-to-end: transcription (WhisperX), frame description (InternVL), scene segmentation, and OCR. Stores timestamp-aligned chunks in hybrid search (OpenSearch + Qdrant). Enables retrieval of video segments by semantic or keyword query, with presigned playback URLs and precise start/end timestamps.

## DocumentRAG
Ingests PDFs and Office documents via Docling: layout parsing, table extraction, and image captioning. Chunks are embedded and stored in hybrid search. Supports passage-level Q&A, cross-document synthesis, and citation-grounded answers. Best for policy documents, reports, and structured knowledge bases.

## GraphRAG
Extracts entities and relationships from content using LLM-powered NLP and builds a Neo4j knowledge graph. Supports multi-hop traversal queries ("How are X and Y related?"), entity disambiguation, and subgraph extraction. Complements vector search for relational reasoning tasks.

## TKG (Temporal Knowledge Graph)
A time-indexed extension of GraphRAG. Entity states and events are timestamped so queries can filter by date range. Use for event timelines, tracking how entities change over time, and answering "What happened to X between date A and date B?" questions.

## RDBMS
Structured data ingested from relational sources (CSV, SQL exports) is queryable via a natural-language-to-SQL pipeline. Supports aggregations, filters, and joins over tabular data. Best for numeric KPIs, ledgers, and any data with a well-defined schema.
"""


async def _gateway_get(mcp: FastMCP, path: str, resource: str, params: dict | None = None) -> dict:
    """GET as the caller: same token resolution as tools (caller JWT over HTTP, own account over stdio)."""
    client = await get_client(mcp.get_context())
    return await client.get_json(path, params=params, tool_name=resource)


def _asset_uri(asset_path: str, version_id: str) -> str:
    # Template params can't contain "/", so the path segment is percent-encoded.
    return f"raptor://assets/{quote(asset_path, safe='')}/{version_id}"


def register(mcp: FastMCP) -> None:

    @mcp.resource(
        "raptor://capabilities",
        mime_type="text/markdown",
        description="Static Markdown describing Raptor's RAG pipelines. "
                    "Inject into LLM system context to guide tool selection.",
    )
    async def get_capabilities() -> str:
        return CAPABILITIES_TEXT

    @mcp.resource(
        "raptor://assets",
        mime_type="application/json",
        description="JSON list of the caller's 100 most recent assets; each has a resource_uri to read it. "
                    "total_count shows if there are more (use raptor_list_assets to page).",
    )
    async def list_assets() -> str:
        data = await _gateway_get(mcp, "/asset/users/commits", "raptor://assets", {"page": 1, "page_size": 100})
        for c in data.get("commits") or []:
            if c.get("asset_path") and c.get("version_id"):
                c["resource_uri"] = _asset_uri(c["asset_path"], c["version_id"])
        return json.dumps(data, ensure_ascii=False, indent=2)

    @mcp.resource(
        "raptor://assets/{asset_path}/{version_id}",
        mime_type="application/json",
        description="Metadata and presigned download URL for one asset version. "
                    "asset_path is percent-encoded (\"/\" as %2F); take the URI from raptor://assets.",
    )
    async def get_asset(asset_path: str, version_id: str) -> str:
        data = await _gateway_get(
            mcp, f"/asset/filedownload/{unquote(asset_path)}/{version_id}", "raptor://assets/{asset_path}/{version_id}")
        return json.dumps(data, ensure_ascii=False, indent=2)
