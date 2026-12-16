"""Entity-relation graph extracted by the LLM, shared by all instances.

Stored as networkx node-link JSON at kg/graph.json in the BlobStore; each
instance caches the parsed graph and reloads it when the version changes.
"""
import json
from typing import Any, Dict, List, Tuple

import networkx as nx
import structlog

from backend.core.storage import SharedJSON
from backend.generation.provider_factory import get_generator

logger = structlog.get_logger()

GRAPH_KEY = "kg/graph.json"

Triple = Tuple[str, str, str, Dict[str, Any]]  # subject, relation, object, edge attrs


# Edge endpoints are stored as "from"/"to": networkx's default "source" key
# would clash with our edge attribute "source" (the document filename).
_LINK_KEYS = {"edges": "edges", "source": "from", "target": "to"}


def _dump(g: nx.DiGraph) -> Dict[str, Any]:
    return nx.node_link_data(g, **_LINK_KEYS)


def _empty():
    return _dump(nx.DiGraph())


def _build(raw) -> nx.DiGraph:
    return nx.node_link_graph(raw, directed=True, **_LINK_KEYS)


class KnowledgeGraph:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._doc = SharedJSON(GRAPH_KEY, empty=_empty, build=_build)

    @property
    def graph(self) -> nx.DiGraph:
        return self._doc.read()

    def extract_triples(self, chunks: List[Dict[str, Any]]) -> List[Triple]:
        """Ask the LLM for triples, chunk by chunk. Pacing for free-tier quotas
        comes from the generator's backoff on 429s, not fixed sleeps."""
        generator = get_generator()
        triples: List[Triple] = []
        for chunk in chunks:
            prompt = f"""Extract all entity-relationship-entity triples from this text.
Return ONLY a JSON array of triples like:
[["Entity A", "relationship", "Entity B"], ...]

Rules:
- Entities should be proper nouns, key concepts, or technical terms
- Relationships should be short verb phrases (e.g., "is part of", "causes", "uses")
- Extract at most 5 triples per chunk
- If no clear triples exist, return []

Text:
{chunk['text'][:1500]}"""
            try:
                content = generator.complete(prompt).strip()
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]
                meta = chunk.get("metadata", {})
                for subj, rel, obj in json.loads(content):
                    triples.append((str(subj), str(rel), str(obj), {
                        "relation": str(rel),
                        "source": meta.get("source", "unknown"),
                        "doc_hash": meta.get("doc_hash", ""),
                        "chunk_text": chunk["text"][:500],
                    }))
            except Exception as e:
                logger.warning("triple_extraction_failed", error=type(e).__name__)
        return triples

    def add_triples(self, triples: List[Triple]) -> None:
        if not triples:
            return

        def mutate(raw):
            g = _build(raw)
            for subj, _, obj, attrs in triples:
                g.add_node(subj, type="entity")
                g.add_node(obj, type="entity")
                g.add_edge(subj, obj, **attrs)
            raw.clear()
            raw.update(_dump(g))

        g = self._doc.update(mutate)
        logger.info("knowledge_graph_updated", nodes=g.number_of_nodes(), edges=g.number_of_edges())

    def extract_and_add(self, chunks: List[Dict[str, Any]]) -> None:
        self.add_triples(self.extract_triples(chunks))

    def remove_where(self, key: str, value: Any) -> None:
        """Drop edges whose attribute `key` == value, then any orphaned nodes."""

        def mutate(raw):
            g = _build(raw)
            g.remove_edges_from([(u, v) for u, v, d in g.edges(data=True) if d.get(key) == value])
            g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0])
            raw.clear()
            raw.update(_dump(g))

        self._doc.update(mutate)

    def query_graph(self, query_entities: List[str], max_hops: int = 2) -> List[Dict]:
        """Find related entities and their connecting edges."""
        graph = self.graph
        results, visited = [], set()
        for entity in query_entities:
            matched = [n for n in graph.nodes() if entity.lower() in n.lower() or n.lower() in entity.lower()]
            for node in matched:
                self._traverse(graph, node, max_hops, visited, results)
        return results[:20]

    def _traverse(self, graph, node, hops_left, visited, results):
        if hops_left <= 0 or node in visited:
            return
        visited.add(node)
        for neighbor in graph.neighbors(node):
            edge = graph[node][neighbor]
            results.append({
                "subject": node,
                "relation": edge.get("relation", "related_to"),
                "object": neighbor,
                "source": edge.get("source", "unknown"),
                "context": edge.get("chunk_text", ""),
            })
            self._traverse(graph, neighbor, hops_left - 1, visited, results)

    def get_stats(self) -> Dict:
        g = self.graph
        return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()}
