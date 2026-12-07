"""Endpoint tests: real FastAPI routes, chunking, BM25, fusion and agent loop;
Gemini, ChromaDB, embedder, reranker and KG extraction are faked (see conftest)."""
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


def test_health_reports_dependencies(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["chromadb"] == "ok"
    assert body["bm25_chunks"] == 0


def test_ingest_indexes_dense_sparse_and_graph(client, fakes):
    resp = ingest(client)

    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "design.md"
    assert body["chunks_indexed"] >= 1
    assert len(fakes["chroma"].collection.rows) == body["chunks_indexed"]
    assert BM25Store.get_instance().get_chunk_count() == body["chunks_indexed"]
    assert len(fakes["kg"].added) == body["chunks_indexed"]
    assert client.get("/documents").json() == {"documents": ["design.md"], "total": 1}


def test_ingest_rejects_unsupported_format(client):
    resp = ingest(client, name="malware.exe", content_type="application/octet-stream")

    assert resp.status_code == 422


def test_ingest_rejects_empty_document(client):
    resp = ingest(client, name="blank.md", body="   \n ")

    assert resp.status_code == 422


def test_ingest_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 0)

    resp = ingest(client)

    assert resp.status_code == 400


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


def test_query_stream_emits_chunks_tokens_done(client, monkeypatch):
    ingest(client)
    monkeypatch.setattr(main, "stream_gemini_response", lambda q, chunks: iter(["Fused ", "with RRF [1]."]))

    resp = client.post("/query/stream", json={"query": "How are results merged?", "top_k": 2})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = sse_events(resp)
    assert events[0]["type"] == "chunks" and len(events[0]["data"]) >= 1
    assert "".join(e["data"] for e in events if e["type"] == "token") == "Fused with RRF [1]."
    assert events[-1] == {"type": "done"}


def test_delete_document_removes_dense_and_sparse_entries(client, fakes):
    ingest(client)
    ingest(client, name="other.md", body="Unrelated notes about deployment on Lambda.")

    resp = client.delete("/documents/design.md")

    assert resp.status_code == 200
    assert resp.json()["chunks_removed"] >= 1
    assert client.get("/documents").json()["documents"] == ["other.md"]
    sources = {c["metadata"]["source"] for c in BM25Store.get_instance().corpus}
    assert sources == {"other.md"}
