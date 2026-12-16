import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

"""Shared test fixtures.

External dependencies (Gemini, ChromaDB, the BGE embedder, the cross-encoder
and Gemini-backed knowledge-graph extraction) are replaced with small in-memory
fakes, so the suite runs offline. Everything else (chunking, BM25, RRF fusion,
the agentic loop, session memory and the FastAPI routes) runs for real.
"""
import os

# Must be set before backend.core.config is imported: env vars take precedence
# over a developer's .env, so a missed mock can never spend real Gemini quota.
os.environ["GEMINI_API_KEY"] = "test-key"
os.environ["LLM_PROVIDER"] = "gemini"
os.environ["STATE_BACKEND"] = "local"
os.environ["VECTOR_STORE"] = "chroma"
os.environ["QUEUE_BACKEND"] = "inline"
# moto: never touch a real AWS account from tests.
os.environ["AWS_ACCESS_KEY_ID"] = "testing"
os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

import math
import re

import pytest

from backend.generation.generator import BaseGenerator
from backend.retrieval.vector_store import VectorStore


def _tokens(text):
    return set(re.findall(r"\w+", text.lower()))


def fake_embed(texts):
    """Deterministic bag-of-words hash embedding (64 dims, L2-normalised)."""
    vectors = []
    for text in texts:
        vec = [0.0] * 64
        for tok in _tokens(text):
            vec[hash(tok) % 64] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class FakeVectorStore(VectorStore):
    """In-memory VectorStore (cosine on pre-normalised vectors)."""

    def __init__(self):
        self.rows = {}  # id -> (embedding, document, metadata)

    def upsert(self, ids, embeddings, documents, metadatas):
        for i, e, d, m in zip(ids, embeddings, documents, metadatas):
            self.rows[i] = (e, d, m)

    def search(self, query_embedding, top_k=15):
        scored = [
            {"id": i, "text": doc, "metadata": meta, "score": sum(a * b for a, b in zip(emb, query_embedding))}
            for i, (emb, doc, meta) in self.rows.items()
        ]
        return sorted(scored, key=lambda h: h["score"], reverse=True)[:top_k]

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)

    def ping(self):
        return None


class FakeReranker:
    """Scores by query/document token overlap instead of a cross-encoder."""

    def rerank(self, query, candidates, top_k):
        q = _tokens(query)
        for c in candidates:
            c["rerank_score"] = float(len(q & _tokens(c["text"])))
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_k]


class FakeKnowledgeGraph:
    def __init__(self):
        self.added = []
        self.removed = []

    def extract_and_add(self, chunks):
        self.added.extend(chunks)

    def remove_where(self, key, value):
        self.removed.append((key, value))

    def query_graph(self, entities, max_hops=2):
        return []

    def get_stats(self):
        return {"nodes": 0, "edges": 0}


class FakeGenerator(BaseGenerator):
    """Scripted LLM. Uses the real BaseGenerator.generate/generate_stream,
    so prompt building, citation parsing and NOT_FOUND handling are exercised."""

    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.calls = []  # (query, chunks) for every answer generation
        self.prompts = []  # every raw prompt sent to complete()/stream()

    def _next(self):
        return self.answers.pop(0) if self.answers else "The answer is supported by the context [1]."

    def generate(self, query, chunks):
        self.calls.append((query, chunks))
        return super().generate(query, chunks)

    def generate_stream(self, query, chunks):
        self.calls.append((query, chunks))
        return super().generate_stream(query, chunks)

    def complete(self, prompt, image=None):
        self.prompts.append(prompt)
        return self._next()

    def stream(self, prompt):
        self.prompts.append(prompt)
        answer = self._next()
        if isinstance(answer, Exception):
            raise answer
        # Split into a few tokens to look like a real stream.
        words = answer.split(" ")
        for i, w in enumerate(words):
            yield w + (" " if i < len(words) - 1 else "")

    def ping(self):
        pass


def reset_process_state(monkeypatch):
    """Forget every per-process cache/singleton: what a brand-new API instance
    (or a cold Lambda) would see. Shared state on disk / in AWS is untouched."""
    from backend.core import queue, security, storage
    from backend.core.memory import ConversationMemory
    from backend.generation import provider_factory
    from backend.retrieval import vector_store
    from backend.retrieval.knowledge_graph import KnowledgeGraph
    from backend.retrieval.reranker import Reranker
    from backend.retrieval.sparse import BM25Store

    storage.reset_stores()
    monkeypatch.setattr(BM25Store, "_instance", None)
    monkeypatch.setattr(KnowledgeGraph, "_instance", None)
    monkeypatch.setattr(ConversationMemory, "_instance", None)
    monkeypatch.setattr(Reranker, "_instance", FakeReranker())
    monkeypatch.setattr(queue, "_queue", None)
    monkeypatch.setattr(security, "limiter", None)
    monkeypatch.setattr(vector_store, "_store", None)
    monkeypatch.setattr(provider_factory, "_generator_cache", None)


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """Wire external dependencies to fakes and give each test its own data dir."""
    from backend.core.config import settings
    from backend.generation import provider_factory
    from backend.retrieval import vector_store
    from backend.retrieval.knowledge_graph import KnowledgeGraph
    import backend.ingestion.embedder as embedder
    import backend.retrieval.fusion as fusion

    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "STATE_REFRESH_S", 0.0)  # always re-validate shared state
    monkeypatch.setattr(settings, "API_KEYS", "")
    reset_process_state(monkeypatch)

    store, kg, gen = FakeVectorStore(), FakeKnowledgeGraph(), FakeGenerator()
    monkeypatch.setattr(vector_store, "_store", store)
    monkeypatch.setattr(KnowledgeGraph, "_instance", kg)
    monkeypatch.setattr(provider_factory, "_generator_cache", gen)
    monkeypatch.setattr(fusion, "embed_texts", fake_embed)
    monkeypatch.setattr(embedder, "embed_texts", fake_embed)

    return {"vectors": store, "kg": kg, "generator": gen, "data_dir": tmp_path / "data"}


@pytest.fixture
def client(fakes):
    from fastapi.testclient import TestClient
    from backend.main import app

    return TestClient(app)


@pytest.fixture
def aws_state(fakes, monkeypatch):
    """STATE_BACKEND=aws against moto's in-memory S3 + DynamoDB + SQS."""
    import boto3
    from moto import mock_aws

    from backend.core import storage
    from backend.core.config import settings

    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="hybridrag-test")
        boto3.client("dynamodb", region_name="us-east-1").create_table(
            TableName="hybridrag-test",
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        queue_url = boto3.client("sqs", region_name="us-east-1").create_queue(QueueName="hybridrag-test")["QueueUrl"]
        monkeypatch.setattr(settings, "STATE_BACKEND", "aws")
        monkeypatch.setattr(settings, "AWS_REGION", "us-east-1")
        monkeypatch.setattr(settings, "S3_BUCKET", "hybridrag-test")
        monkeypatch.setattr(settings, "DYNAMODB_TABLE", "hybridrag-test")
        monkeypatch.setattr(settings, "SQS_QUEUE_URL", queue_url)
        storage.reset_stores()
        yield {**fakes, "queue_url": queue_url}
        storage.reset_stores()
