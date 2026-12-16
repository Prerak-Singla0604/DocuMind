"""BM25 keyword search over a corpus shared by all instances.

The corpus (chunk id, text, metadata) is a JSON document in the BlobStore at
bm25/corpus.json. Each instance builds its BM25Okapi index from it and
rebuilds only when the stored version changes. JSON instead of pickle: the
store is shared, and unpickling shared data would execute arbitrary code.
"""
import re
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

from backend.core.storage import SharedJSON

CORPUS_KEY = "bm25/corpus.json"


def _tokenize(text: str) -> list:
    return re.findall(r'\w+', text.lower())


class _Index:
    def __init__(self, raw: Dict[str, Any]):
        self.corpus: List[Dict[str, Any]] = raw["chunks"]
        self.bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.corpus]) if self.corpus else None


class BM25Store:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._doc = SharedJSON(CORPUS_KEY, empty=lambda: {"chunks": []}, build=_Index)

    @property
    def corpus(self) -> List[Dict[str, Any]]:
        return self._doc.read().corpus

    def add(self, chunks: List[Dict[str, Any]]) -> None:
        """Insert or replace chunks by id ({"id", "text", "metadata"}): re-processing
        the same document is idempotent."""
        new_ids = {c["id"] for c in chunks}

        def mutate(raw):
            raw["chunks"] = [c for c in raw["chunks"] if c["id"] not in new_ids] + list(chunks)

        self._doc.update(mutate)

    def remove_where(self, key: str, value: Any) -> int:
        """Delete chunks whose metadata[key] == value. Returns how many were removed."""
        removed = {"n": 0}

        def mutate(raw):
            before = len(raw["chunks"])
            raw["chunks"] = [c for c in raw["chunks"] if c["metadata"].get(key) != value]
            removed["n"] = before - len(raw["chunks"])

        self._doc.update(mutate)
        return removed["n"]

    def get_chunk_count(self) -> int:
        return len(self.corpus)

    def search(self, query: str, top_k: int = 15) -> List[Dict[str, Any]]:
        index = self._doc.read()
        if not index.bm25:
            return []
        scores = index.bm25.get_scores(_tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: min(top_k, len(scores))]
        return [{**index.corpus[i], "score": float(scores[i])} for i in top]
