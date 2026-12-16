"""Queue backends, Pinecone adapter and the real (non-fake) knowledge graph."""
import json

from backend.core import queue as queue_mod
from backend.core.config import settings


def test_local_thread_queue_processes_jobs_in_background(client, fakes, monkeypatch):
    monkeypatch.setattr(settings, "QUEUE_BACKEND", "local")
    monkeypatch.setattr(queue_mod, "_queue", None)

    submitted = client.post("/ingest", files={"file": ("a.md", b"Some text about BM25 and RRF.", "text/markdown")})

    assert submitted.status_code == 202
    assert submitted.json()["status"] == "queued"  # returned before processing
    queue_mod.get_queue().join()
    assert client.get(submitted.json()["status_url"]).json()["status"] == "succeeded"


def test_requeue_pending_resends_unfinished_local_jobs(fakes, monkeypatch):
    from backend.core.storage import get_kv_store

    sent = []

    class Recorder(queue_mod.JobQueue):
        def send(self, job_id):
            sent.append(job_id)

    monkeypatch.setattr(settings, "QUEUE_BACKEND", "local")
    monkeypatch.setattr(queue_mod, "_queue", Recorder())
    kv = get_kv_store()
    kv.put("job#a", {"job_id": "a", "status": "queued"})
    kv.put("job#b", {"job_id": "b", "status": "succeeded"})

    assert queue_mod.requeue_pending() == 1
    assert sent == ["a"]


def test_sqs_queue_sends_job_id(aws_state):
    import boto3

    queue_mod.SQSQueue().send("job-123")

    sqs = boto3.client("sqs", region_name="us-east-1")
    msgs = sqs.receive_message(QueueUrl=aws_state["queue_url"], MaxNumberOfMessages=1)["Messages"]
    assert json.loads(msgs[0]["Body"]) == {"job_id": "job-123"}


class FakePineconeIndex:
    def __init__(self):
        self.vectors, self.upsert_batches = {}, []

    def upsert(self, vectors, namespace):
        self.upsert_batches.append(len(vectors))
        for v in vectors:
            self.vectors[v["id"]] = v

    def query(self, vector, top_k, include_metadata, namespace):
        matches = [{"id": i, "score": 0.9, "metadata": dict(v["metadata"])} for i, v in list(self.vectors.items())[:top_k]]
        return {"matches": matches}

    def delete(self, ids, namespace):
        for i in ids:
            self.vectors.pop(i, None)

    def describe_index_stats(self):
        return {}


def test_pinecone_store_maps_text_metadata_and_batches():
    from backend.retrieval.vector_store import PineconeVectorStore

    index = FakePineconeIndex()
    store = PineconeVectorStore(index=index)
    ids = [f"c{i}" for i in range(250)]
    store.upsert(ids, [[0.1]] * 250, [f"text {i}" for i in range(250)], [{"source": "a.md"}] * 250)

    assert index.upsert_batches == [100, 100, 50]
    hit = store.search([0.1], top_k=1)[0]
    assert hit == {"id": "c0", "text": "text 0", "metadata": {"source": "a.md"}, "score": 0.9}

    store.delete(ids[:10])
    assert len(index.vectors) == 240


def test_pinecone_store_truncates_oversized_text():
    from backend.retrieval.vector_store import PineconeVectorStore

    index = FakePineconeIndex()
    PineconeVectorStore(index=index).upsert(["big"], [[0.1]], ["x" * 100_000], [{}])

    assert len(index.vectors["big"]["metadata"]["text"].encode()) == PineconeVectorStore.MAX_TEXT_BYTES


def test_knowledge_graph_is_shared_and_removable(fakes):
    from backend.retrieval.knowledge_graph import KnowledgeGraph

    a, b = KnowledgeGraph(), KnowledgeGraph()  # two instances, one store
    fakes["generator"].answers = ['[["BM25", "is fused with", "Dense Retrieval"]]', '```json\n[["RRF", "merges", "BM25"]]\n```']
    a.extract_and_add([
        {"text": "BM25 is fused with dense retrieval.", "metadata": {"source": "x.md", "doc_hash": "h1"}},
        {"text": "RRF merges BM25.", "metadata": {"source": "y.md", "doc_hash": "h2"}},
    ])

    assert b.get_stats() == {"nodes": 3, "edges": 2}
    facts = b.query_graph(["RRF"])
    assert {"subject": "RRF", "relation": "merges", "object": "BM25", "source": "y.md", "context": "RRF merges BM25."} in facts

    a.remove_where("doc_hash", "h1")
    assert b.get_stats() == {"nodes": 2, "edges": 1}
