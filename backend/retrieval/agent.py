"""Self-correcting RAG loop, shared by /query and /query/stream.

1. Retrieve (hybrid search) and generate an answer to the original question.
2. Check whether the answer looks grounded (not a refusal, long enough, cited).
3. If not, ask the LLM to rewrite the search query and try again (max MAX_RETRIES).

`agentic_events` yields the loop as events so the streaming endpoint can send
tokens as they arrive; `agentic_query` drains the same loop for the JSON API.
"""
import re
from typing import Any, Dict, Iterator, Tuple

import structlog

from backend.generation.generator import extract_sources
from backend.generation.provider_factory import get_generator
from backend.retrieval.fusion import hybrid_search

logger = structlog.get_logger()

MAX_RETRIES = 2

Event = Tuple[str, Any]


def agentic_events(query: str, top_k: int = 5, stream: bool = False) -> Iterator[Event]:
    """Yields ("chunks", list), ("token", str), ("retry", dict) and finally ("result", dict).

    With stream=True each attempt's answer is streamed token by token; a
    ("retry", ...) event tells the client to discard the previous attempt.
    """
    generator = get_generator()
    current_query = query
    total_latency_ms = 0

    for attempt in range(MAX_RETRIES + 1):
        retrieval = hybrid_search(current_query, top_k)
        chunks = retrieval["chunks"]
        total_latency_ms += retrieval["latency_ms"]
        yield "chunks", chunks

        # Always answer the user's original question, even after a rewrite.
        if stream:
            parts = []
            for token in generator.generate_stream(query, chunks):
                parts.append(token)
                yield "token", token
            answer = "".join(parts)
            sources = extract_sources(answer, chunks)
        else:
            answer, sources = generator.generate(query, chunks)
            yield "token", answer

        if _check_groundedness(answer) or attempt == MAX_RETRIES:
            yield "result", {
                "answer": answer,
                "sources": sources,
                "chunks": chunks,
                "latency_ms": total_latency_ms,
                "attempts": attempt + 1,
                "final_query": current_query,
            }
            return

        current_query = _rewrite_query(query, chunks, generator)
        logger.info("answer_not_grounded_retrying", attempt=attempt + 1, rewritten_query=current_query)
        yield "retry", {"attempt": attempt + 2, "query": current_query}


def agentic_query(query: str, top_k: int = 5) -> Dict[str, Any]:
    for kind, payload in agentic_events(query, top_k, stream=False):
        if kind == "result":
            return payload
    raise RuntimeError("agent loop ended without a result")  # unreachable


def _check_groundedness(answer: str) -> bool:
    """Simple heuristic: check if the answer is a refusal or too short."""
    refusal_phrases = [
        "not found in documents",
        "i don't have enough information",
        "the provided context does not",
        "no relevant information"
    ]
    answer_lower = answer.lower().strip()

    if any(phrase in answer_lower for phrase in refusal_phrases):
        return False
    if len(answer_lower) < 30:
        return False
    # Check if citations exist
    if not re.findall(r'\[\d+\]', answer):
        return False
    return True


def _rewrite_query(original_query: str, failed_chunks: list, generator) -> str:
    """Use the LLM to rewrite the query for better retrieval."""
    chunk_summaries = "\n".join([c["text"][:100] for c in failed_chunks[:3]])

    rewrite_prompt = f"""The following search query did not return useful results:
Query: {original_query}

The retrieved context was about:
{chunk_summaries}

Rewrite the query to find better results. Use different keywords, synonyms, or rephrase the question.
Return ONLY the rewritten query, nothing else."""

    try:
        rewritten = generator.complete(rewrite_prompt).strip()
        return rewritten or original_query
    except Exception as exc:
        # A failed rewrite shouldn't fail the request: retry with a simple variant.
        logger.warning("query_rewrite_failed", error=type(exc).__name__)
        return f"explain {original_query}"
