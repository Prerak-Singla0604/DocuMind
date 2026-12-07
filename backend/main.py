import json
import os
import shutil
import tempfile
import time
import uuid
from typing import Optional

import structlog
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.core.memory import ConversationMemory
from backend.core.observability import RequestContextMiddleware, configure_logging
from backend.core.security import rate_limited, require_api_key
from backend.generation.generator import LLMError, LLMRateLimitError
from backend.generation.provider_factory import get_generator
from backend.ingestion.chunker import chunk_document
from backend.ingestion.embedder import embed_texts
from backend.ingestion.loaders import load_document
from backend.ingestion.table_extractor import extract_tables_from_pdf
from backend.ingestion.visual_extractor import extract_visual_chunks
from backend.retrieval.agent import agentic_events, agentic_query
from backend.retrieval.dense import ChromaDBStore
from backend.retrieval.knowledge_graph import KnowledgeGraph
from backend.retrieval.sparse import BM25Store

configure_logging(settings.LOG_LEVEL)
logger = structlog.get_logger()
app = FastAPI(title="HybridRAG-Engine")
app.add_middleware(RequestContextMiddleware)

if not settings.api_keys:
    logger.warning("auth_disabled", hint="set API_KEYS to require an X-API-Key header")

@app.post("/ingest")
def ingest_document(file: UploadFile = File(...), _client: str = Depends(rate_limited("ingest", "RATE_LIMIT_INGEST_PER_MIN"))):
    start_time = time.time()
    temp_dir = tempfile.gettempdir()
    temp_file_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")
    
    try:
        # 1. Save uploaded file temporarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        file_size = os.path.getsize(temp_file_path)
        if file_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB}MB")

        # 2. Extract Text
        try:
            text = load_document(temp_file_path, file.content_type)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to process file: {str(e)}")

        if not text.strip():
            raise HTTPException(status_code=422, detail="Extracted text is empty")

        # 3. Chunk Text
        chunks = chunk_document(text, file.filename)
        chunk_texts = [c.text for c in chunks]
        
        # 4. Embed Chunks
        embeddings = embed_texts(chunk_texts)
        
        # 5. Store in ChromaDB (Dense)
        chroma = ChromaDBStore.get_instance()
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [c.metadata for c in chunks]
        
        chroma.upsert(ids, embeddings, chunk_texts, metadatas)
        
        # 6. Store in BM25 (Sparse)
        bm25 = BM25Store.get_instance()
        sparse_chunks = []
        for i in range(len(chunks)):
            sparse_chunks.append({
                "id": ids[i],
                "text": chunk_texts[i],
                "metadata": metadatas[i]
            })

        # 4b. Extract visual content (images/diagrams) — PDF only
        visual_chunks = []
        table_chunks = []
        ext = file.filename.split('.')[-1].lower()
        if ext == 'pdf':
            visual_chunks = extract_visual_chunks(temp_file_path, file.filename)
            table_chunks = extract_tables_from_pdf(temp_file_path, file.filename)

        # 4c. Embed visual + table chunks
        extra_texts = [vc["text"] for vc in visual_chunks] + [tc["text"] for tc in table_chunks]
        extra_metadatas = [vc["metadata"] for vc in visual_chunks] + [tc["metadata"] for tc in table_chunks]
        if extra_texts:
            extra_embeddings = embed_texts(extra_texts)
            extra_ids = [str(uuid.uuid4()) for _ in extra_texts]
            chroma.upsert(extra_ids, extra_embeddings, extra_texts, extra_metadatas)
            # Add to BM25
            for j in range(len(extra_texts)):
                sparse_chunks.append({
                    "id": extra_ids[j],
                    "text": extra_texts[j],
                    "metadata": extra_metadatas[j]
                })

        bm25.build(sparse_chunks)

        # 7. Build Knowledge Graph (async-safe — runs in background)
        kg = KnowledgeGraph.get_instance()
        kg_chunks = [{"text": c.text, "metadata": c.metadata} for c in chunks]
        kg.extract_and_add(kg_chunks)

        duration_ms = int((time.time() - start_time) * 1000)
        logger.info("ingestion_complete", filename=file.filename, chunks=len(chunks), duration_ms=duration_ms)
        
        return {
            "chunks_indexed": len(chunks),
            "visual_chunks": len(visual_chunks),
            "table_chunks": len(table_chunks),
            "source": file.filename,
            "duration_ms": duration_ms
        }
        
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=settings.TOP_K_DEFAULT, ge=1, le=50)
    session_id: Optional[str] = None


def _llm_http_error(exc: LLMError) -> HTTPException:
    if isinstance(exc, LLMRateLimitError):
        return HTTPException(
            status_code=429,
            detail="The language model is rate limited. Please retry shortly.",
            headers={"Retry-After": str(exc.retry_after_s)},
        )
    return HTTPException(status_code=503, detail="The language model is temporarily unavailable.")


@app.post("/session")
def create_session():
    memory = ConversationMemory.get_instance()
    session_id = memory.create_session()
    return {"session_id": session_id}


@app.post("/query")
def query_documents(request: QueryRequest, _client: str = Depends(rate_limited("query", "RATE_LIMIT_QUERY_PER_MIN"))):
    memory = ConversationMemory.get_instance()
    try:
        result = agentic_query(memory.contextualize(request.session_id, request.query), request.top_k)
    except LLMError as exc:
        logger.warning("query_llm_error", error=str(exc))
        raise _llm_http_error(exc)
    except Exception:
        logger.exception("query_failed")
        raise HTTPException(status_code=500, detail="Internal server error during query processing")

    memory.record_exchange(request.session_id, request.query, result["answer"])
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "chunks": result["chunks"],
        "latency_ms": result["latency_ms"],
        "attempts": result["attempts"],
    }


@app.post("/query/stream")
def query_documents_stream(request: QueryRequest, _client: str = Depends(rate_limited("query", "RATE_LIMIT_QUERY_PER_MIN"))):
    """Server-Sent Events over the same agentic loop and session memory as /query.

    Events: chunks (retrieved context), token, retry (discard the streamed
    attempt; a rewritten query is being tried), error, done (final sources).
    """
    memory = ConversationMemory.get_instance()
    effective_query = memory.contextualize(request.session_id, request.query)

    def sse(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    def event_stream():
        try:
            for kind, payload in agentic_events(effective_query, request.top_k, stream=True):
                if kind == "result":
                    memory.record_exchange(request.session_id, request.query, payload["answer"])
                    yield sse({"type": "done", "sources": payload["sources"], "attempts": payload["attempts"]})
                else:
                    yield sse({"type": kind, "data": payload})
        except LLMError as exc:
            # Headers (200) are already sent, so errors are reported in-band.
            logger.warning("stream_llm_error", error=str(exc))
            status = 429 if isinstance(exc, LLMRateLimitError) else 503
            yield sse({"type": "error", "status": status, "message": _llm_http_error(exc).detail})
        except Exception:
            logger.exception("stream_failed")
            yield sse({"type": "error", "status": 500, "message": "Internal server error"})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _timed_check(fn) -> dict:
    start = time.perf_counter()
    try:
        detail = fn() or {}
        return {"status": "ok", "latency_ms": int((time.perf_counter() - start) * 1000), **detail}
    except Exception as exc:
        return {"status": "error", "latency_ms": int((time.perf_counter() - start) * 1000), "error": type(exc).__name__}


@app.get("/health")
def health_check(deep: bool = False):
    """Per-dependency status. 200 when every check passes, 503 otherwise.

    The LLM is only contacted with ?deep=true (a model-metadata lookup, not a
    generation), so frequent liveness probes don't spend API quota.
    """
    def llm():
        if settings.LLM_PROVIDER.lower() == "gemini" and not settings.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY not set")
        if deep:
            get_generator().ping()
        return {"provider": settings.LLM_PROVIDER, "checked": "live" if deep else "config"}

    checks = {
        "chromadb": _timed_check(lambda: ChromaDBStore.get_instance().client.heartbeat() and None),
        "bm25": _timed_check(lambda: {"chunks": BM25Store.get_instance().get_chunk_count()}),
        "knowledge_graph": _timed_check(lambda: KnowledgeGraph.get_instance().get_stats()),
        "llm": _timed_check(llm),
    }
    healthy = all(c["status"] == "ok" for c in checks.values())
    return JSONResponse(status_code=200 if healthy else 503, content={"status": "ok" if healthy else "degraded", "checks": checks})


@app.get("/documents")
def list_documents():
    """List all ingested documents."""
    chroma = ChromaDBStore.get_instance()
    # Get all unique sources from ChromaDB metadata
    results = chroma.collection.get(include=["metadatas"])
    sources = set()
    for meta in results["metadatas"]:
        if meta:
            sources.add(meta.get("source", "unknown"))
    return {"documents": list(sources), "total": len(sources)}

@app.delete("/documents/{filename}")
def delete_document(filename: str, _client: str = Depends(require_api_key)):
    """Delete all chunks for a specific document."""
    chroma = ChromaDBStore.get_instance()
    # Find all IDs with this source
    results = chroma.collection.get(
        where={"source": filename},
        include=["metadatas"]
    )
    if results["ids"]:
        chroma.collection.delete(ids=results["ids"])
    
    # Rebuild BM25 without this document
    from backend.retrieval.sparse import _tokenize
    from rank_bm25 import BM25Okapi  # pyrefly: ignore [missing-import]
    bm25 = BM25Store.get_instance()
    bm25.corpus = [c for c in bm25.corpus if c["metadata"].get("source") != filename]
    if bm25.corpus:
        tokenized = [_tokenize(c["text"]) for c in bm25.corpus]
        bm25.bm25 = BM25Okapi(tokenized)
    else:
        bm25.bm25 = None
    bm25.save()
    
    return {"deleted": filename, "chunks_removed": len(results["ids"])}

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", error=type(exc).__name__, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"},
    )

# Mount Frontend UI
from fastapi.staticfiles import StaticFiles  # noqa: E402

ui_path = os.path.join(os.path.dirname(__file__), "ui")
if os.path.exists(ui_path):
    app.mount("/ui", StaticFiles(directory=ui_path, html=True), name="ui")


