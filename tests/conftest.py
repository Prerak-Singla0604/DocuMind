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

import math
import re

import pytest

from backend.generation.generator import BaseGenerator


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


class FakeCollection:
    def __init__(self):
        self.rows = {}  # id -> (embedding, document, metadata)

    def get(self, where=None, include=None):
        ids = [
            i for i, (_, _, meta) in self.rows.items()
            if not where or all(meta.get(k) == v for k, v in where.items())
        ]
        return {"ids": ids, "metadatas": [self.rows[i][2] for i in ids]}

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)


class FakeChroma:
    """Stands in for ChromaDBStore (same public surface used by the app)."""

    def __init__(self):
        self.collection = FakeCollection()
        self.client = self  # so health check can call client.heartbeat()

    def heartbeat(self):
        return 1

    def upsert(self, ids, embeddings, documents, metadatas):
        for i, e, d, m in zip(ids, embeddings, documents, metadatas):
            self.collection.rows[i] = (e, d, m)

    def dense_search(self, query_embedding, top_k=15):
        scored = []
        for i, (emb, doc, meta) in self.collection.rows.items():
            score = sum(a * b for a, b in zip(emb, query_embedding))
            scored.append({"id": i, "text": doc, "metadata": meta, "score": score})
        scored.sort(key=lambda h: h["score"], reverse=True)
        return scored[:top_k]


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

    def extract_and_add(self, chunks):
        self.added.extend(chunks)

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


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """Wire every singleton/external dependency to a fake; isolate disk state."""
    # BM25 and the KG persist to relative "data/..." paths: keep them in tmp.
    monkeypatch.chdir(tmp_path)

    from backend.core.config import settings
    from backend.core.memory import ConversationMemory
    from backend.generation import provider_factory
    from backend.retrieval.dense import ChromaDBStore
    from backend.retrieval.knowledge_graph import KnowledgeGraph
    from backend.retrieval.reranker import Reranker
    from backend.retrieval.sparse import BM25Store
    from backend.core import security
    import backend.main as main
    import backend.retrieval.fusion as fusion

    chroma, kg, gen = FakeChroma(), FakeKnowledgeGraph(), FakeGenerator()
    monkeypatch.setattr(ChromaDBStore, "_instance", chroma)
    monkeypatch.setattr(Reranker, "_instance", FakeReranker())
    monkeypatch.setattr(KnowledgeGraph, "_instance", kg)
    monkeypatch.setattr(BM25Store, "_instance", BM25Store())
    monkeypatch.setattr(ConversationMemory, "_instance", ConversationMemory())
    monkeypatch.setattr(provider_factory, "_generator_cache", gen)
    monkeypatch.setattr(fusion, "embed_texts", fake_embed)
    monkeypatch.setattr(main, "embed_texts", fake_embed)
    monkeypatch.setattr(security, "limiter", security.FixedWindowRateLimiter())
    monkeypatch.setattr(settings, "API_KEYS", "")

    return {"chroma": chroma, "kg": kg, "generator": gen}


@pytest.fixture
def client(fakes):
    from fastapi.testclient import TestClient
    from backend.main import app

    return TestClient(app)
