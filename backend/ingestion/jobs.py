"""Asynchronous, idempotent document ingestion.

/ingest -> submit_upload(): store the file, create a job, enqueue it, return.
worker  -> process_job():   extract, chunk, embed, index (dense, BM25, graph).

Idempotency:
* The SHA-256 of the file bytes is the idempotency key. Uploading the same
  bytes again returns the existing job instead of indexing twice.
* Chunk IDs are derived from that hash and the chunk position, so a retried
  or redelivered job (SQS is at-least-once) overwrites rather than duplicates.
* Uploading a *changed* file with the same name replaces the old version once
  the new one is indexed, so the document is never missing in between.

KV records: job#<id> (status for GET /jobs/{id}) and doc#<sha256> (registry).
"""
import hashlib
import os
import tempfile
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import structlog

from backend.core.queue import get_queue
from backend.core.storage import get_blob_store, get_kv_store

logger = structlog.get_logger()

SUPPORTED_EXTENSIONS = {"pdf", "txt", "md", "html", "htm", "docx", "pptx", "csv", "xlsx"}


class InvalidUpload(ValueError):
    pass


def _job_key(job_id: str) -> str:
    return f"job#{job_id}"


def _doc_key(content_hash: str) -> str:
    return f"doc#{content_hash}"


def safe_filename(name: Optional[str]) -> str:
    base = os.path.basename((name or "").replace("\\", "/")).strip()
    if not base or base in (".", ".."):
        raise InvalidUpload("Missing file name")
    return base[:200]


def submit_upload(filename: str, content_type: Optional[str], data: bytes) -> Tuple[Dict[str, Any], bool]:
    """Returns (job, duplicate). duplicate=True means these exact bytes were
    already queued or indexed and no new work was scheduled."""
    filename = safe_filename(filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidUpload(f"Unsupported file format: .{ext or '?'}")
    if not data.strip():
        raise InvalidUpload("File is empty")

    kv, blobs = get_kv_store(), get_blob_store()
    content_hash = hashlib.sha256(data).hexdigest()
    existing = kv.get(_doc_key(content_hash))
    if existing and existing["status"] != "failed":
        return kv.get(_job_key(existing["job_id"])), True

    job_id = uuid.uuid4().hex
    upload_key = f"uploads/{content_hash}/{filename}"
    blobs.put(upload_key, data)
    job = {
        "job_id": job_id,
        "status": "queued",
        "filename": filename,
        "content_type": content_type or "",
        "content_hash": content_hash,
        "upload_key": upload_key,
        "created_at": time.time(),
    }
    kv.put(_job_key(job_id), job)
    doc = {"content_hash": content_hash, "source": filename, "job_id": job_id, "upload_key": upload_key, "status": "queued"}
    if existing:  # previous attempt failed: take over the registry entry
        kv.put(_doc_key(content_hash), doc)
    elif not kv.put(_doc_key(content_hash), doc, if_absent=True):
        # Lost a race with an identical concurrent upload: use its job.
        kv.delete(_job_key(job_id))
        return kv.get(_job_key(kv.get(_doc_key(content_hash))["job_id"])), True

    get_queue().send(job_id)
    logger.info("ingest_job_queued", job_id=job_id, filename=filename, bytes=len(data))
    return job, False


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    return get_kv_store().get(_job_key(job_id))


def process_job(job_id: str) -> Dict[str, Any]:
    """Index one uploaded document. Safe to run more than once for the same job."""
    kv = get_kv_store()
    job = kv.get(_job_key(job_id))
    if job is None:
        raise KeyError(f"Unknown job {job_id}")
    if job["status"] == "succeeded":
        return job  # duplicate delivery

    started = time.time()
    job = kv.update(_job_key(job_id), {"status": "processing", "started_at": started, "attempts": job.get("attempts", 0) + 1})
    log = logger.bind(job_id=job_id, filename=job["filename"])
    try:
        result = _index_document(job)
    except Exception as exc:
        kv.update(_job_key(job_id), {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:300]}", "finished_at": time.time()})
        kv.update(_doc_key(job["content_hash"]), {"status": "failed"})
        log.warning("ingest_job_failed", error=type(exc).__name__)
        raise

    kv.update(_doc_key(job["content_hash"]), {"status": "indexed", "chunk_ids": result.pop("chunk_ids"), "indexed_at": time.time()})
    # Replace older versions of the same file name only now that the new one is searchable.
    for old in kv.scan("doc#"):
        if old["source"] == job["filename"] and old["content_hash"] != job["content_hash"] and old["status"] == "indexed":
            _remove_document(old)
            log.info("replaced_previous_version", old_hash=old["content_hash"][:12])

    duration_ms = int((time.time() - started) * 1000)
    job = kv.update(_job_key(job_id), {"status": "succeeded", "finished_at": time.time(), "duration_ms": duration_ms, **result})
    log.info("ingest_job_succeeded", duration_ms=duration_ms, **result)
    return job


def _index_document(job: Dict[str, Any]) -> Dict[str, Any]:
    from backend.ingestion.chunker import chunk_document
    from backend.ingestion.embedder import embed_texts
    from backend.ingestion.loaders import load_document
    from backend.ingestion.table_extractor import extract_tables_from_pdf
    from backend.ingestion.visual_extractor import extract_visual_chunks
    from backend.retrieval.knowledge_graph import KnowledgeGraph
    from backend.retrieval.sparse import BM25Store
    from backend.retrieval.vector_store import get_vector_store

    got = get_blob_store().get(job["upload_key"])
    if got is None:
        raise FileNotFoundError(job["upload_key"])
    filename, content_hash = job["filename"], job["content_hash"]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, filename)
        with open(path, "wb") as f:
            f.write(got[0])
        text = load_document(path, job["content_type"])
        if not text.strip():
            raise ValueError("Extracted text is empty")
        text_chunks = [{"text": c.text, "metadata": c.metadata} for c in chunk_document(text, filename)]
        visual, tables = [], []
        if filename.lower().endswith(".pdf"):
            visual = extract_visual_chunks(path, filename)
            tables = extract_tables_from_pdf(path, filename)

    items: List[Dict[str, Any]] = text_chunks + visual + tables
    for i, item in enumerate(items):
        item["id"] = f"{content_hash[:16]}-{i:05d}"
        item["metadata"] = {**item["metadata"], "doc_hash": content_hash}

    texts = [it["text"] for it in items]
    get_vector_store().upsert([it["id"] for it in items], embed_texts(texts), texts, [it["metadata"] for it in items])
    BM25Store.get_instance().add([{"id": it["id"], "text": it["text"], "metadata": it["metadata"]} for it in items])
    KnowledgeGraph.get_instance().extract_and_add(text_chunks)

    return {
        "chunk_ids": [it["id"] for it in items],
        "chunks_indexed": len(text_chunks),
        "visual_chunks": len(visual),
        "table_chunks": len(tables),
    }


def list_documents() -> List[str]:
    return sorted({d["source"] for d in get_kv_store().scan("doc#") if d["status"] == "indexed"})


def delete_document(filename: str) -> int:
    """Remove every indexed version of `filename`. Returns chunks removed."""
    removed = 0
    for doc in get_kv_store().scan("doc#"):
        if doc["source"] == filename:
            removed += len(doc.get("chunk_ids", []))
            _remove_document(doc)
    return removed


def _remove_document(doc: Dict[str, Any]) -> None:
    from backend.retrieval.knowledge_graph import KnowledgeGraph
    from backend.retrieval.sparse import BM25Store
    from backend.retrieval.vector_store import get_vector_store

    get_vector_store().delete(doc.get("chunk_ids", []))
    BM25Store.get_instance().remove_where("doc_hash", doc["content_hash"])
    KnowledgeGraph.get_instance().remove_where("doc_hash", doc["content_hash"])
    get_blob_store().delete(doc["upload_key"])
    get_kv_store().delete(_doc_key(doc["content_hash"]))
