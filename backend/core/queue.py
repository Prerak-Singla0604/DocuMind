"""Where ingestion jobs go after /ingest accepts an upload.

QUEUE_BACKEND=local  -> a background thread in this API process (dev). Jobs
                        still queued when the process stops are re-enqueued on
                        the next startup (see requeue_pending).
QUEUE_BACKEND=sqs    -> an SQS message; the worker Lambda processes it.
QUEUE_BACKEND=inline -> processed synchronously inside send() (tests, debugging).
"""
import json
import queue
import threading
from typing import Optional

import structlog

from backend.core.config import settings

logger = structlog.get_logger()


class JobQueue:
    def send(self, job_id: str) -> None:
        raise NotImplementedError


def _run(job_id: str) -> None:
    from backend.ingestion.jobs import process_job

    try:
        process_job(job_id)
    except Exception:
        # process_job has already recorded the failure on the job.
        logger.exception("ingest_job_failed", job_id=job_id)


class InlineQueue(JobQueue):
    def send(self, job_id):
        _run(job_id)


class LocalThreadQueue(JobQueue):
    def __init__(self):
        self._q: "queue.Queue[str]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="ingest-worker", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            job_id = self._q.get()
            try:
                _run(job_id)
            finally:
                self._q.task_done()

    def send(self, job_id):
        self._q.put(job_id)

    def join(self):
        """Block until every queued job has been processed (tests)."""
        self._q.join()


class SQSQueue(JobQueue):
    def __init__(self, client=None):
        import boto3

        self.sqs = client or boto3.client("sqs", region_name=settings.AWS_REGION)

    def send(self, job_id):
        self.sqs.send_message(QueueUrl=settings.SQS_QUEUE_URL, MessageBody=json.dumps({"job_id": job_id}))


_queue: Optional[JobQueue] = None


def get_queue() -> JobQueue:
    global _queue
    if _queue is None:
        backend = settings.QUEUE_BACKEND
        _queue = SQSQueue() if backend == "sqs" else InlineQueue() if backend == "inline" else LocalThreadQueue()
    return _queue


def requeue_pending() -> int:
    """Local backend only: re-send jobs left 'queued' by a previous process."""
    if settings.QUEUE_BACKEND != "local":
        return 0
    from backend.core.storage import get_kv_store

    pending = [j for j in get_kv_store().scan("job#") if j.get("status") in ("queued", "processing")]
    for job in pending:
        get_queue().send(job["job_id"])
    if pending:
        logger.info("requeued_pending_jobs", count=len(pending))
    return len(pending)
