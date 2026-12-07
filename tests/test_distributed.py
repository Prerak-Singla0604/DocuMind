"""Statelessness: a second API instance (fresh process memory, same shared
storage and vector store) must see the same documents, sessions, jobs and
answers as the instance that did the work."""
import pytest

from tests.conftest import reset_process_state

DOC = (
    "Hybrid search combines dense retrieval with sparse BM25 keyword search. "
    "Results are merged with reciprocal rank fusion and reranked by a cross-encoder."
)


def new_instance(monkeypatch, fakes):
    """Drop every in-process cache, keeping only what lives outside the process."""
    from fastapi.testclient import TestClient

    from backend.core import storage
    from backend.core.config import settings
    from backend.generation import provider_factory
    from backend.retrieval import vector_store
    from backend.retrieval.knowledge_graph import KnowledgeGraph

    backend_is_aws = settings.STATE_BACKEND == "aws"
    reset_process_state(monkeypatch)
    if backend_is_aws:
        storage.reset_stores()
    # External services are shared by both instances.
    monkeypatch.setattr(vector_store, "_store", fakes["vectors"])
    monkeypatch.setattr(KnowledgeGraph, "_instance", fakes["kg"])
    monkeypatch.setattr(provider_factory, "_generator_cache", fakes["generator"])
    from backend.main import app

    return TestClient(app)


@pytest.fixture(params=["local", "aws"])
def env(request, fakes):
    return request.getfixturevalue("aws_state") if request.param == "aws" else fakes


def test_second_instance_gives_same_answer_and_shares_session(env, monkeypatch):
    a = new_instance(monkeypatch, env)
    job = a.post("/ingest", files={"file": ("design.md", DOC.encode(), "text/markdown")}).json()
    session = a.post("/session").json()["session_id"]
    q = {"query": "How are dense and sparse results merged?", "top_k": 3, "session_id": session}
    answer_a = a.post("/query", json=q).json()

    b = new_instance(monkeypatch, env)

    assert b.get(f"/jobs/{job['job_id']}").json()["status"] == "succeeded"
    assert b.get("/documents").json()["documents"] == ["design.md"]
    assert b.get("/health").json()["checks"]["bm25"]["chunks"] == len(env["vectors"].rows)

    answer_b = b.post("/query", json={**q, "session_id": None}).json()
    assert answer_b["answer"] == answer_a["answer"]
    assert [c["id"] for c in answer_b["chunks"]] == [c["id"] for c in answer_a["chunks"]]

    # Follow-up on instance B uses the history written by instance A.
    b.post("/query", json={"query": "and how is it reranked?", "session_id": session})
    assert "How are dense and sparse results merged?" in env["generator"].calls[-1][0]


def test_redelivered_job_does_not_duplicate_chunks(env, monkeypatch):
    from backend.ingestion import jobs
    from backend.retrieval.sparse import BM25Store

    a = new_instance(monkeypatch, env)
    job_id = a.post("/ingest", files={"file": ("design.md", DOC.encode(), "text/markdown")}).json()["job_id"]
    counts = (len(env["vectors"].rows), BM25Store.get_instance().get_chunk_count())

    # SQS is at-least-once: simulate the same message arriving again mid-flight.
    from backend.core.storage import get_kv_store
    get_kv_store().update(f"job#{job_id}", {"status": "processing"})
    jobs.process_job(job_id)

    assert (len(env["vectors"].rows), BM25Store.get_instance().get_chunk_count()) == counts
    assert jobs.get_job(job_id)["attempts"] == 2


def test_rate_limit_is_shared_across_instances_on_aws(aws_state, monkeypatch):
    from backend.core import security
    from backend.core.config import settings

    monkeypatch.setattr(settings, "RATE_LIMIT_INGEST_PER_MIN", 2)
    statuses = []
    for i in range(3):  # each request on a brand-new instance
        client = new_instance(monkeypatch, aws_state)
        limiter = security._default_limiter()
        assert limiter._kv is not None  # DynamoDB-backed on AWS
        limiter._clock = lambda: 1_000_020.0  # same window for every instance
        monkeypatch.setattr(security, "limiter", limiter)
        statuses.append(client.post("/ingest", files={"file": (f"d{i}.md", f"doc {i} text".encode(), "text/markdown")}).status_code)

    assert statuses == [202, 202, 429]
