"""Stand-ins for the heavy retrieval modules, so the MCP layer can be tested
without ChromaDB, torch, sentence-transformers or a Gemini key."""
import sys
import types

CHUNKS = [
    {
        "id": "c1",
        "text": "Refunds are issued within 14 days of the return request.",
        "metadata": {"source": "policy.pdf", "chunk_type": "text", "page_number": 3},
        "rerank_score": 4.2,
    },
    {
        "id": "c2",
        "text": "Shipping is free for orders above 50 dollars. " + "x" * 3000,
        "metadata": {"source": "shipping.docx", "chunk_type": "text"},
        "rerank_score": 1.1,
    },
    {
        "id": "kg_a_b",
        "text": "[Knowledge Graph] Refund requires Receipt. Context: policy",
        "metadata": {"source": "policy.pdf", "chunk_type": "graph"},
        "rerank_score": 0.5,
    },
]

METADATAS = [
    {"source": "policy.pdf"},
    {"source": "policy.pdf"},
    {"source": "shipping.docx"},
    None,
    {"chunk_type": "text"},
]

SECRET = "AIza-secret-key-should-not-leak"


class State:
    calls = []
    fail = False


def _module(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


def install(fail=False):
    """Register fake backend.retrieval.* modules in sys.modules."""
    State.calls = []
    State.fail = fail

    fusion = _module("backend.retrieval.fusion")

    def hybrid_search(query, top_k=5):
        State.calls.append(("hybrid_search", query, top_k))
        if State.fail:
            raise ConnectionError(f"chroma down, key={SECRET}")
        return {"chunks": [dict(c, metadata=dict(c["metadata"])) for c in CHUNKS[:top_k]], "latency_ms": 12}

    fusion.hybrid_search = hybrid_search

    agent = _module("backend.retrieval.agent")

    def agentic_query(query, top_k=5, session_history=""):
        State.calls.append(("agentic_query", query, top_k))
        if State.fail:
            raise RuntimeError(f"gemini failed, key={SECRET}")
        return {
            "answer": "Refunds take 14 days [1].",
            "sources": ["shipping.docx", "policy.pdf"],
            "chunks": CHUNKS[:2],
            "latency_ms": 50,
            "attempts": 2,
            "final_query": "refund time",
        }

    agent.agentic_query = agentic_query

    dense = _module("backend.retrieval.dense")

    class _Collection:
        def get(self, include=None):
            State.calls.append(("collection.get", tuple(include or [])))
            if State.fail:
                raise ConnectionError(f"chroma down, key={SECRET}")
            return {"metadatas": list(METADATAS)}

    class ChromaDBStore:
        _instance = None

        @classmethod
        def get_instance(cls):
            if cls._instance is None:
                cls._instance = cls()
                cls._instance.collection = _Collection()
            return cls._instance

    dense.ChromaDBStore = ChromaDBStore


def uninstall():
    for name in ("backend.retrieval.fusion", "backend.retrieval.agent", "backend.retrieval.dense"):
        sys.modules.pop(name, None)
