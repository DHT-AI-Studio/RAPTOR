import reranker_agent as agent
from models import RerankerRequest


def _candidates():
    return [{"id": "a", "content": "x", "score": 0.3}, {"id": "b", "content": "y", "score": 0.2},
            {"id": "a", "content": "x", "score": 0.3}, {"id": "c", "content": "z", "score": 0.1}]


def test_module25_failure_keeps_the_incoming_order(monkeypatch):
    monkeypatch.setattr(agent, "_rerank_module25", lambda *a, **kw: None)
    result = agent._do_rerank(RerankerRequest(query="q", candidates=_candidates(), top_k=2))
    assert result.source == "reranker:rrf"
    assert [h.id for h in result.hits] == ["a", "b"]


def test_module25_scores_are_used_when_available(monkeypatch):
    monkeypatch.setattr(agent, "_rerank_module25", lambda q, c, k, *a: [dict(c[2], score=0.9)])
    result = agent._do_rerank(RerankerRequest(query="q", candidates=_candidates(), top_k=2))
    assert result.source == "reranker:module25"
    assert [(h.id, h.score) for h in result.hits] == [("c", 0.9)]
