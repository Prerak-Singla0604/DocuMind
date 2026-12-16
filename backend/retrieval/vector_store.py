"""Dense vector storage behind one interface.

VECTOR_STORE=chroma   -> ChromaDB server (local Docker Compose).
VECTOR_STORE=pinecone -> Pinecone serverless (HTTPS, so Lambda can reach it
                         without a VPC or NAT Gateway).

Embeddings from different models are not comparable: an index must be
filled and queried with the same EMBED model and dimension.
"""
from typing import Any, Dict, List, Optional

from backend.core.config import settings

Hit = Dict[str, Any]  # {"id", "text", "metadata", "score"}


class VectorStore:
    def upsert(self, ids: List[str], embeddings: List[List[float]], documents: List[str], metadatas: List[Dict[str, Any]]) -> None:
        raise NotImplementedError

    def search(self, query_embedding: List[float], top_k: int = 15) -> List[Hit]:
        raise NotImplementedError

    def delete(self, ids: List[str]) -> None:
        raise NotImplementedError

    def ping(self) -> None:
        """Raise if the store is unreachable."""
        raise NotImplementedError


class ChromaVectorStore(VectorStore):
    def __init__(self, client=None):
        import chromadb

        self.client = client or chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
        self.collection = self.client.get_or_create_collection(name="rag_corpus", metadata={"hnsw:space": "cosine"})

    def upsert(self, ids, embeddings, documents, metadatas):
        if ids:
            self.collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    def search(self, query_embedding, top_k=15):
        res = self.collection.query(query_embeddings=[query_embedding], n_results=top_k, include=["documents", "metadatas", "distances"])
        if not res or not res["ids"] or not res["ids"][0]:
            return []
        return [
            # Chroma returns cosine distance; similarity = 1 - distance.
            {"id": i, "text": d, "metadata": m, "score": 1.0 - dist}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def delete(self, ids):
        if ids:
            self.collection.delete(ids=ids)

    def ping(self):
        self.client.heartbeat()


class PineconeVectorStore(VectorStore):
    # Pinecone limits metadata to 40 KB per vector; chunk text lives in metadata.
    MAX_TEXT_BYTES = 30_000
    BATCH = 100

    def __init__(self, index=None):
        if index is None:
            from pinecone import Pinecone

            index = Pinecone(api_key=settings.PINECONE_API_KEY).Index(settings.PINECONE_INDEX)
        self.index = index
        self.namespace = settings.PINECONE_NAMESPACE

    def upsert(self, ids, embeddings, documents, metadatas):
        vectors = [
            {"id": i, "values": e, "metadata": {**m, "text": d.encode()[: self.MAX_TEXT_BYTES].decode(errors="ignore")}}
            for i, e, d, m in zip(ids, embeddings, documents, metadatas)
        ]
        for start in range(0, len(vectors), self.BATCH):
            self.index.upsert(vectors=vectors[start : start + self.BATCH], namespace=self.namespace)

    def search(self, query_embedding, top_k=15):
        res = self.index.query(vector=query_embedding, top_k=top_k, include_metadata=True, namespace=self.namespace)
        hits = []
        for match in _get(res, "matches") or []:
            meta = dict(_get(match, "metadata") or {})
            text = meta.pop("text", "")
            hits.append({"id": _get(match, "id"), "text": text, "metadata": meta, "score": float(_get(match, "score"))})
        return hits

    def delete(self, ids):
        for start in range(0, len(ids), 1000):
            self.index.delete(ids=ids[start : start + 1000], namespace=self.namespace)

    def ping(self):
        self.index.describe_index_stats()


def _get(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = PineconeVectorStore() if settings.VECTOR_STORE == "pinecone" else ChromaVectorStore()
    return _store
