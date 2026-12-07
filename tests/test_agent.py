import pytest

from backend.retrieval import agent
from backend.retrieval.agent import _check_groundedness


@pytest.mark.parametrize("answer", [
    "Not found in documents.",
    "I don't have enough information to answer that question [1].",
    "The provided context does not mention the pricing model at all [2].",
    "There is no relevant information about this in the sources [1].",
])
def test_refusals_are_not_grounded(answer):
    assert _check_groundedness(answer) is False


def test_short_answer_is_not_grounded():
    assert _check_groundedness("Yes [1].") is False


def test_answer_without_citation_is_not_grounded():
    assert _check_groundedness("BM25 and dense retrieval are fused with reciprocal rank fusion.") is False


def test_cited_substantive_answer_is_grounded():
    assert _check_groundedness("BM25 and dense retrieval are fused with reciprocal rank fusion [1][3].") is True


def test_refusal_check_is_case_insensitive():
    assert _check_groundedness("NOT FOUND IN DOCUMENTS, sorry about that [1].") is False


def _stub_search(calls):
    def search(query, top_k):
        calls.append(query)
        return {"chunks": [{"id": "1", "text": "ctx", "metadata": {"source": "doc.md"}}], "latency_ms": 1}
    return search


def test_agent_retries_with_rewritten_query_until_grounded(monkeypatch, fakes):
    searches = []
    monkeypatch.setattr(agent, "hybrid_search", _stub_search(searches))
    monkeypatch.setattr(agent, "_rewrite_query", lambda q, chunks, gen: "rewritten " + q)
    fakes["generator"].answers = ["Not found in documents.", "Fusion uses reciprocal rank fusion [1]."]

    result = agent.agentic_query("how is fusion done", top_k=3)

    assert result["attempts"] == 2
    assert searches == ["how is fusion done", "rewritten how is fusion done"]
    assert result["answer"] == "Fusion uses reciprocal rank fusion [1]."
    # Generation always answers the user's original question, not the rewrite.
    assert all(q == "how is fusion done" for q, _ in fakes["generator"].calls)


def test_agent_gives_up_after_max_retries(monkeypatch, fakes):
    searches = []
    monkeypatch.setattr(agent, "hybrid_search", _stub_search(searches))
    monkeypatch.setattr(agent, "_rewrite_query", lambda q, chunks, gen: q)
    fakes["generator"].answers = ["Not found in documents."] * 10

    result = agent.agentic_query("unanswerable", top_k=3)

    assert result["attempts"] == agent.MAX_RETRIES + 1
    assert len(searches) == agent.MAX_RETRIES + 1
    assert result["answer"] == "Not found in documents."
