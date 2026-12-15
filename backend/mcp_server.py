"""MCP server for HybridRAG-Engine (stdio).

Exposes the existing retrieval pipeline as read-only tools so that MCP clients
(Claude Desktop, Claude Code, Cursor, ...) can query the documents that were
already ingested through the web UI / FastAPI service.

Tools:
    search_documents(query, top_k)  reranked chunks with sources (no LLM call)
    ask_documents(query, top_k)     cited answer from the agentic retry loop
    list_documents()                names of the indexed documents

Nothing here writes or deletes data. Run it from anywhere with:

    python -m backend.mcp_server

stdout is reserved for the MCP protocol, so all logging goes to stderr.
"""
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError

try:
    from mcp.types import ToolAnnotations
except ImportError:  # very old SDKs have no tool annotations
    ToolAnnotations = None

REPO_ROOT = Path(__file__).resolve().parent.parent
# Lets `python backend/mcp_server.py` find the `backend` package from any directory.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_TOP_K = 20
MAX_QUERY_CHARS = 2000
MAX_TEXT_CHARS = 1500

mcp = _Server(
    "hybrid-rag-engine",
    instructions=(
        "Read-only access to documents indexed by HybridRAG-Engine. "
        "Use search_documents to get raw reranked passages, ask_documents for a "
        "cited answer, and list_documents to see what is indexed."
    ),
)


def _tool(**kwargs):
    """Register a read-only tool, tolerating SDK versions without annotations."""
    if ToolAnnotations is not None:
        try:
            return mcp.tool(
                annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
                **kwargs,
            )
        except TypeError:
            pass
    return mcp.tool(**kwargs)


def _clean_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty string")
    query = query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise ToolError(f"query is too long (max {MAX_QUERY_CHARS} characters)")
    return query


def _clean_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ToolError("top_k must be an integer")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ToolError(f"top_k must be between 1 and {MAX_TOP_K}")
    return top_k


def _log_failure(tool_name: str, exc: Exception) -> None:
    print(f"[hybrid-rag-mcp] {tool_name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


_HINTS = {
    "ask_documents": (
        "Check that the LLM is configured (GEMINI_API_KEY is valid, or LLM_PROVIDER=ollama "
        "with Ollama running), that ChromaDB is running (CHROMA_HOST / CHROMA_PORT) and "
        "that documents were ingested. The server log on stderr has the details."
    ),
}
_DEFAULT_HINT = (
    "Check that ChromaDB is running (CHROMA_HOST / CHROMA_PORT), that documents were "
    "ingested, and that the server log on stderr has the details."
)


def _root_cause(exc: BaseException) -> BaseException:
    """tenacity's RetryError hides the real failure (e.g. a 401 from Gemini) in
    `last_attempt`; report that one so the client sees what actually went wrong."""
    last_attempt = getattr(exc, "last_attempt", None)
    if last_attempt is not None:
        try:
            inner = last_attempt.exception()
        except Exception:
            inner = None
        if inner is not None:
            return inner
    return exc


def _unavailable(tool_name: str, exc: Exception) -> ToolError:
    """A short error for the client. The full detail goes to stderr only."""
    _log_failure(tool_name, exc)
    cause = _root_cause(exc)
    return ToolError(f"{tool_name} failed ({type(cause).__name__}). {_HINTS.get(tool_name, _DEFAULT_HINT)}")


def _finite_or_none(value: Any):
    """JSON has no NaN/Infinity: a non-finite score would make strict clients
    reject the whole result, so it is reported as null instead."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_chunk(rank: int, chunk: Dict[str, Any]) -> Dict[str, Any]:
    metadata = chunk.get("metadata") or {}
    text = str(chunk.get("text", ""))
    truncated = len(text) > MAX_TEXT_CHARS
    item = {
        "rank": rank,
        "source": metadata.get("source", "unknown"),
        "chunk_type": metadata.get("chunk_type", "text"),
        "score": _finite_or_none(chunk.get("rerank_score")),
        "text": text[:MAX_TEXT_CHARS],
        "truncated": truncated,
    }
    if "page_number" in metadata:
        item["page"] = metadata["page_number"]
    return item


@_tool()
def search_documents(query: str, top_k: int = 5) -> Dict[str, Any]:
    """Search the indexed documents with hybrid retrieval and return the best passages.

    Runs dense (BGE) + BM25 search, merges them with Reciprocal Rank Fusion,
    reranks with a cross-encoder and adds knowledge-graph facts. It does not
    call an LLM. Each result has its source file, page (when known), a
    relevance score and the passage text.

    Args:
        query: What to look for, in plain language.
        top_k: How many reranked passages to return (1-20). Up to 3 knowledge-graph
            facts (chunk_type "graph") may be added after them.
    """
    query = _clean_query(query)
    top_k = _clean_top_k(top_k)
    try:
        from backend.retrieval.fusion import hybrid_search

        result = hybrid_search(query, top_k)
    except Exception as exc:
        raise _unavailable("search_documents", exc) from exc

    chunks: List[Dict[str, Any]] = result.get("chunks") or []
    return {
        "query": query,
        "results": [_format_chunk(i + 1, c) for i, c in enumerate(chunks)],
        "latency_ms": result.get("latency_ms"),
    }


@_tool()
def ask_documents(query: str, top_k: int = 5) -> Dict[str, Any]:
    """Answer a question from the indexed documents with inline [N] citations.

    Uses the agentic loop: retrieve, generate with the configured LLM, check
    the answer is grounded, and rewrite the query and retry (up to 2 times) if
    it is not. Needs the LLM provider (for example GEMINI_API_KEY) to be set.

    Args:
        query: The question to answer.
        top_k: How many passages the answer may use (1-20).
    """
    query = _clean_query(query)
    top_k = _clean_top_k(top_k)
    try:
        from backend.retrieval.agent import agentic_query

        result = agentic_query(query, top_k)
    except Exception as exc:
        raise _unavailable("ask_documents", exc) from exc

    chunks: List[Dict[str, Any]] = result.get("chunks") or []
    return {
        "answer": result.get("answer", ""),
        "sources": sorted(result.get("sources") or []),
        "attempts": result.get("attempts"),
        "final_query": result.get("final_query"),
        "latency_ms": result.get("latency_ms"),
        "passages": [_format_chunk(i + 1, c) for i, c in enumerate(chunks)],
    }


@_tool()
def list_documents() -> Dict[str, Any]:
    """List the names of all documents currently indexed."""
    try:
        from backend.retrieval.dense import ChromaDBStore

        found = ChromaDBStore.get_instance().collection.get(include=["metadatas"])
    except Exception as exc:
        raise _unavailable("list_documents", exc) from exc

    sources = set()
    for meta in found.get("metadatas") or []:
        if meta:
            sources.add(meta.get("source", "unknown"))
    documents = sorted(sources)
    return {"documents": documents, "total": len(documents)}


def _route_logs_to_stderr() -> None:
    """structlog prints to stdout by default, which would corrupt the MCP stream."""
    try:
        import structlog
    except ImportError:
        return
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))


def main() -> None:
    # The pipeline reads .env and data/*.pkl relative to the repo root.
    os.chdir(REPO_ROOT)
    _route_logs_to_stderr()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
