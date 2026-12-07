import json
import time
from contextlib import asynccontextmanager
from typing import Optional

import structlog
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.core.memory import ConversationMemory
from backend.core.observability import RequestContextMiddleware, configure_logging
from backend.core.queue import requeue_pending
from backend.core.security import rate_limited, require_api_key
from backend.core.storage import get_kv_store
from backend.generation.generator import LLMError, LLMRateLimitError
from backend.generation.provider_factory import get_generator
from backend.ingestion import jobs
from backend.retrieval.agent import agentic_events, agentic_query
from backend.retrieval.knowledge_graph import KnowledgeGraph
from backend.retrieval.sparse import BM25Store
from backend.retrieval.vector_store import get_vector_store

configure_logging(settings.LOG_LEVEL)
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(_app):
    requeue_pending()  # local queue only: resume jobs a previous process left behind
    yield


app = FastAPI(title="HybridRAG-Engine", lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)

if not settings.api_keys:
    logger.warning("auth_disabled", hint="set API_KEYS to require an X-API-Key header")


@app.post("/ingest", status_code=202)
def ingest_document(file: UploadFile = File(...), _client: str = Depends(rate_limited("ingest", "RATE_LIMIT_INGEST_PER_MIN"))):
    """Accept an upload and queue it for indexing. Returns immediately with a
    job ID; poll GET /jobs/{job_id}. Re-uploading identical bytes returns the
    existing job (`duplicate: true`) instead of indexing again."""
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB}MB")
    try:
        job, duplicate = jobs.submit_upload(file.filename, file.content_type, data)
    except jobs.InvalidUpload as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    # 202: new work queued. 200: these bytes were already queued/indexed.
    return JSONResponse(status_code=200 if duplicate else 202, content=_job_view(job, duplicate=duplicate))


def _job_view(job: dict, **extra) -> dict:
    public = ("job_id", "status", "filename", "content_hash", "created_at", "started_at", "finished_at",
              "duration_ms", "attempts", "chunks_indexed", "visual_chunks", "table_chunks", "error")
    return {**{k: job[k] for k in public if k in job}, "status_url": f"/jobs/{job['job_id']}", **extra}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_view(job)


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

    def vector_store():
        get_vector_store().ping()
        return {"backend": settings.VECTOR_STORE}

    def state_store():
        get_kv_store().get("health#probe")  # a read round-trip (DynamoDB or local dir)
        return {"backend": settings.STATE_BACKEND}

    checks = {
        "vector_store": _timed_check(vector_store),
        "state_store": _timed_check(state_store),
        "bm25": _timed_check(lambda: {"chunks": BM25Store.get_instance().get_chunk_count()}),
        "knowledge_graph": _timed_check(lambda: KnowledgeGraph.get_instance().get_stats()),
        "llm": _timed_check(llm),
    }
    healthy = all(c["status"] == "ok" for c in checks.values())
    return JSONResponse(status_code=200 if healthy else 503, content={"status": "ok" if healthy else "degraded", "checks": checks})


@app.get("/documents")
def list_documents():
    """Documents whose indexing has finished."""
    docs = jobs.list_documents()
    return {"documents": docs, "total": len(docs)}


@app.delete("/documents/{filename}")
def delete_document(filename: str, _client: str = Depends(require_api_key)):
    """Remove a document from the vector store, BM25 corpus and knowledge graph."""
    return {"deleted": filename, "chunks_removed": jobs.delete_document(filename)}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", error=type(exc).__name__, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


# Mount Frontend UI
import os  # noqa: E402

from fastapi.staticfiles import StaticFiles  # noqa: E402

ui_path = os.path.join(os.path.dirname(__file__), "ui")
if os.path.exists(ui_path):
    app.mount("/ui", StaticFiles(directory=ui_path, html=True), name="ui")
