"""Endpoint tests: real FastAPI routes, chunking, BM25, fusion, agent loop,
job pipeline and local shared storage; Gemini, the vector store, embedder,
reranker and KG extraction are faked (see conftest). QUEUE_BACKEND=inline,
so /ingest finishes the job before responding."""
import json

import backend.main as main
from backend.core.config import settings
from backend.retrieval.sparse import BM25Store

DOC = (
    "# Retrieval\n\n"
    "Hybrid search combines dense retrieval in ChromaDB with sparse BM25 keyword search.\n\n"
    "Results are merged with reciprocal rank fusion and reranked by a cross-encoder.\n"
)


def ingest(client, name="design.md", body=DOC, content_type="text/markdown"):
    return client.post("/ingest", files={"file": (name, body.encode(), content_type)})


def sse_events(response):
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_health_reports_each_dependency(client):
    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert set(body["checks"]) == {"vector_store", "state_store", "bm25", "knowledge_graph", "llm"}
    assert body["checks"]["bm25"]["chunks"] == 0
    assert body["checks"]["llm"]["checked"] == "config"


def test_health_is_503_when_a_dependency_fails(client, fakes, monkeypatch):
    def down():
        raise ConnectionError("vector store unreachable")

    monkeypatch.setattr(fakes["vectors"], "ping", down)

    resp = client.get("/health")

    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["checks"]["vector_store"]["status"] == "error"
    assert resp.json()["checks"]["vector_store"]["error"] == "ConnectionError"


def test_deep_health_pings_llm(client, fakes, monkeypatch):
    pings = []
    monkeypatch.setattr(fakes["generator"], "ping", lambda: pings.append(1))

    assert client.get("/health?deep=true").json()["checks"]["llm"]["checked"] == "live"
    assert pings == [1]


def test_ingest_queues_job_and_job_indexes_everything(client, fakes):
    resp = ingest(client)

    assert resp.status_code == 202
    submitted = resp.json()
    assert submitted["duplicate"] is False
    assert submitted["status_url"] == f"/jobs/{submitted['job_id']}"

    job = client.get(submitted["status_url"]).json()
    assert job["status"] == "succeeded"
    assert job["filename"] == "design.md"
    assert job["chunks_indexed"] >= 1
    assert len(fakes["vectors"].rows) == job["chunks_indexed"]
    assert BM25Store.get_instance().get_chunk_count() == job["chunks_indexed"]
    assert len(fakes["kg"].added) == job["chunks_indexed"]
    assert client.get("/documents").json() == {"documents": ["design.md"], "total": 1}


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404


def test_reuploading_identical_file_is_idempotent(client, fakes):
    first = ingest(client).json()

    again = ingest(client)

    assert again.status_code == 200
    assert again.json()["duplicate"] is True
    assert again.json()["job_id"] == first["job_id"]
    job = client.get(first["status_url"]).json()
    assert len(fakes["vectors"].rows) == job["chunks_indexed"]
    assert BM25Store.get_instance().get_chunk_count() == job["chunks_indexed"]


def test_uploading_changed_file_replaces_previous_version(client, fakes):
    ingest(client, body=DOC)
    ingest(client, body="Completely rewritten design: retrieval now uses SPLADE.")

    assert client.get("/documents").json()["documents"] == ["design.md"]
    texts = [doc for _, doc, _ in fakes["vectors"].rows.values()]
    assert all("SPLADE" in t for t in texts)
    assert all("SPLADE" in c["text"] for c in BM25Store.get_instance().corpus)
    assert len(fakes["kg"].removed) == 1  # old version's graph edges dropped


def test_failed_job_reports_error_and_can_be_retried(client, fakes, monkeypatch):
    import backend.ingestion.embedder as embedder

    def broken(texts):
        raise RuntimeError("embedding backend down")

    monkeypatch.setattr(embedder, "embed_texts", broken)
    failed = ingest(client).json()
    job = client.get(failed["status_url"]).json()
    assert job["status"] == "failed"
    assert "embedding backend down" in job["error"]
    assert client.get("/documents").json()["total"] == 0

    from tests.conftest import fake_embed
    monkeypatch.setattr(embedder, "embed_texts", fake_embed)
    retried = ingest(client)
    assert retried.status_code == 202  # a failed upload is not a duplicate
    assert client.get(retried.json()["status_url"]).json()["status"] == "succeeded"


def test_ingest_rejects_unsupported_format(client):
    resp = ingest(client, name="malware.exe", content_type="application/octet-stream")

    assert resp.status_code == 422


def test_ingest_rejects_empty_document(client):
    resp = ingest(client, name="blank.md", body="   \n ")

    assert resp.status_code == 422


def test_ingest_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 0)

    resp = ingest(client)

    assert resp.status_code == 413


def test_ingest_ignores_path_components_in_filename(client):
    job = ingest(client, name="../../etc/design.md").json()

    assert job["filename"] == "design.md"


def test_query_returns_grounded_answer_with_sources(client, fakes):
    ingest(client)

    resp = client.post("/query", json={"query": "How are BM25 and dense results merged?", "top_k": 2})

    assert resp.status_code == 200
    body = resp.json()
    assert body["attempts"] == 1
    assert body["sources"] == ["design.md"]
    assert 1 <= len(body["chunks"]) <= 2
    assert "[1]" in body["answer"]


def test_query_with_session_uses_previous_turns(client, fakes):
    ingest(client)
    session_id = client.post("/session").json()["session_id"]

    client.post("/query", json={"query": "What does hybrid search combine?", "session_id": session_id})
    client.post("/query", json={"query": "And how is it reranked?", "session_id": session_id})

    second_prompt_query = fakes["generator"].calls[-1][0]
    assert "What does hybrid search combine?" in second_prompt_query
    assert "And how is it reranked?" in second_prompt_query


def test_query_failure_returns_500_without_leaking_details(client, fakes, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("secret upstream detail")

    monkeypatch.setattr(main, "agentic_query", boom)

    resp = client.post("/query", json={"query": "anything"})

    assert resp.status_code == 500
    assert "secret" not in resp.text


def test_query_stream_emits_chunks_tokens_done(client, fakes):
    ingest(client)
    fakes["generator"].answers = ["Dense and sparse results are fused with RRF [1]."]

    resp = client.post("/query/stream", json={"query": "How are results merged?", "top_k": 2})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = sse_events(resp)
    assert events[0]["type"] == "chunks" and len(events[0]["data"]) >= 1
    assert "".join(e["data"] for e in events if e["type"] == "token") == "Dense and sparse results are fused with RRF [1]."
    assert events[-1] == {"type": "done", "sources": ["design.md"], "attempts": 1}


def test_query_stream_runs_agentic_retry(client, fakes):
    ingest(client)
    # attempt 1 answer (ungrounded) -> rewrite -> attempt 2 answer (grounded)
    fakes["generator"].answers = ["Not found in documents.", "reciprocal rank fusion", "Merged via reciprocal rank fusion [1]."]

    events = sse_events(client.post("/query/stream", json={"query": "How are results merged?"}))

    kinds = [e["type"] for e in events]
    assert kinds.count("chunks") == 2
    retry = next(e for e in events if e["type"] == "retry")
    assert retry["data"] == {"attempt": 2, "query": "reciprocal rank fusion"}
    after_retry = kinds.index("retry")
    assert "".join(e["data"] for e in events[after_retry:] if e["type"] == "token") == "Merged via reciprocal rank fusion [1]."
    assert events[-1]["attempts"] == 2


def test_query_stream_uses_session_memory(client, fakes):
    ingest(client)
    session_id = client.post("/session").json()["session_id"]

    client.post("/query/stream", json={"query": "What does hybrid search combine?", "session_id": session_id})
    client.post("/query/stream", json={"query": "And how is it reranked?", "session_id": session_id})

    second_query = fakes["generator"].calls[-1][0]
    assert "What does hybrid search combine?" in second_query
    assert "And how is it reranked?" in second_query


def test_query_stream_reports_llm_errors_in_band(client, fakes):
    from backend.generation.generator import LLMRateLimitError

    ingest(client)
    fakes["generator"].answers = [LLMRateLimitError("quota")]

    events = sse_events(client.post("/query/stream", json={"query": "How are results merged?"}))

    assert events[-1]["type"] == "error"
    assert events[-1]["status"] == 429


def test_query_maps_llm_rate_limit_to_429(client, monkeypatch):
    from backend.generation.generator import LLMRateLimitError

    def limited(*args, **kwargs):
        raise LLMRateLimitError("quota")

    monkeypatch.setattr(main, "agentic_query", limited)

    resp = client.post("/query", json={"query": "anything"})

    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "60"


def test_query_maps_llm_outage_to_503(client, monkeypatch):
    from backend.generation.generator import LLMUnavailableError

    def down(*args, **kwargs):
        raise LLMUnavailableError("timeout")

    monkeypatch.setattr(main, "agentic_query", down)

    assert client.post("/query", json={"query": "anything"}).status_code == 503


def test_query_validates_input(client):
    assert client.post("/query", json={"query": ""}).status_code == 422
    assert client.post("/query", json={"query": "ok", "top_k": 0}).status_code == 422


def test_delete_document_removes_dense_and_sparse_entries(client, fakes):
    ingest(client)
    ingest(client, name="other.md", body="Unrelated notes about deployment on Lambda.")

    resp = client.delete("/documents/design.md")

    assert resp.status_code == 200
    assert resp.json()["chunks_removed"] >= 1
    assert client.get("/documents").json()["documents"] == ["other.md"]
    sources = {c["metadata"]["source"] for c in BM25Store.get_instance().corpus}
    assert sources == {"other.md"}
    assert {m["source"] for _, _, m in fakes["vectors"].rows.values()} == {"other.md"}


# --- auth, rate limiting, request IDs -----------------------------------------

def test_protected_routes_require_api_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "API_KEYS", "k-alpha, k-beta")

    assert ingest(client).status_code == 401
    assert client.post("/query", json={"query": "x"}).status_code == 401
    assert client.post("/query/stream", json={"query": "x"}).status_code == 401
    assert client.delete("/documents/design.md").status_code == 401
    assert client.post("/query", json={"query": "x"}, headers={"X-API-Key": "wrong"}).status_code == 401
    # Read-only routes stay open.
    assert client.get("/health").status_code == 200
    assert client.get("/documents").status_code == 200

    ok = client.post("/ingest", files={"file": ("d.md", DOC.encode(), "text/markdown")}, headers={"X-API-Key": "k-beta"})
    assert ok.status_code == 202


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_QUERY_PER_MIN", 2)
    monkeypatch.setattr(main, "agentic_query", lambda q, k: {"answer": "a", "sources": [], "chunks": [], "latency_ms": 0, "attempts": 1})

    codes = [client.post("/query", json={"query": "x"}).status_code for _ in range(3)]

    assert codes == [200, 200, 429]
    resp = client.post("/query", json={"query": "x"})
    assert 1 <= int(resp.headers["retry-after"]) <= 60


def test_rate_limits_are_per_api_key(client, monkeypatch):
    monkeypatch.setattr(settings, "API_KEYS", "k-alpha,k-beta")
    monkeypatch.setattr(settings, "RATE_LIMIT_QUERY_PER_MIN", 1)
    monkeypatch.setattr(main, "agentic_query", lambda q, k: {"answer": "a", "sources": [], "chunks": [], "latency_ms": 0, "attempts": 1})

    def post(key):
        return client.post("/query", json={"query": "x"}, headers={"X-API-Key": key}).status_code

    assert [post("k-alpha"), post("k-alpha"), post("k-beta")] == [200, 429, 200]


def test_request_id_is_generated_or_propagated(client):
    generated = client.get("/health").headers["x-request-id"]
    assert len(generated) == 32

    assert client.get("/health", headers={"X-Request-ID": "trace-123"}).headers["x-request-id"] == "trace-123"
    # Malformed IDs (log-injection attempts) are replaced.
    assert client.get("/health", headers={"X-Request-ID": "bad id {inject}"}).headers["x-request-id"] != "bad id {inject}"
