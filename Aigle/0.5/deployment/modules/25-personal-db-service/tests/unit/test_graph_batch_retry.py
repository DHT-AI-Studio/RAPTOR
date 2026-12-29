import json

import httpx
import pytest
from app.services import graph_extractor as ge

_OK = {"moments": [{"moment_index": 0, "entity_names": ["Reggie"]}]}


class _Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body or {"result": {"response": json.dumps(_OK)}}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=None)


def _client(script, seen):
    class _C:
        def __init__(self, timeout=None, **kw):
            seen.append(timeout)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **kw):
            step = script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step

    return _C


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    async def _sleep(_s):
        return None

    monkeypatch.setattr(ge.asyncio, "sleep", _sleep)


async def test_batch_uses_the_configured_timeout_and_retries_a_timeout(monkeypatch):
    seen = []
    monkeypatch.setattr(ge.httpx, "AsyncClient", _client([httpx.ReadTimeout("slow"), _Resp()], seen))
    monkeypatch.setattr(ge.settings, "graph_extraction_batch_timeout", 300.0)
    monkeypatch.setattr(ge.settings, "graph_extraction_batch_retries", 1)
    out = await ge.extract_moment_entities_batched([("c1", "Reggie talks to Peter")])
    assert out == {"c1": ["Reggie"]}
    assert seen == [300.0, 300.0]


async def test_batch_is_skipped_once_retries_run_out(monkeypatch):
    seen = []
    monkeypatch.setattr(ge.httpx, "AsyncClient", _client([httpx.ReadTimeout("a"), httpx.ReadTimeout("b")], seen))
    monkeypatch.setattr(ge.settings, "graph_extraction_batch_retries", 1)
    assert await ge.extract_moment_entities_batched([("c1", "text")]) == {}
    assert len(seen) == 2


async def test_a_guardrail_block_is_not_retried(monkeypatch):
    seen = []
    blocked = _Resp(400, {"detail": {"error_type": "PolicyViolationError", "category": "S8", "direction": "input"}})
    monkeypatch.setattr(ge.httpx, "AsyncClient", _client([blocked, _Resp()], seen))
    monkeypatch.setattr(ge.settings, "graph_extraction_batch_retries", 3)
    assert await ge.extract_moment_entities_batched([("c1", "text")]) == {}
    assert len(seen) == 1
