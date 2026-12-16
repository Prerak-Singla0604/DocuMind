"""Phase 5 evaluation on eval/datasets/freestack.json.

Runs the real pipeline in-process (no API server needed):

  1. Ingest the test PDF through the normal job path (idempotent: the SHA-256
     of the bytes is the job key, so re-running does not duplicate chunks).
  2. Retrieval: hybrid_search(question, top_k) for every item. A chunk is
     "gold" when it contains >= GOLD_CONTAINMENT of the word tokens of a line
     the item cites (its "ref" lines in the source markdown). Reported: hit@1,
     hit@3, hit@k and MRR@k over items whose gold text exists in the index.
     Knowledge-graph facts appended after the reranked chunks are not ranked.
  3. Answers: agentic_query(question, top_k), the same loop /query runs.
     Answers, contexts and attempts are saved for scoring by ragas_score.py.

Everything is written to --out as raw per-item records plus the aggregates
computed from them; nothing is estimated or filled in.

Usage (from the repo root):
  QUEUE_BACKEND=inline python -m eval.run_freestack --pdf path/to/RAG_Pipeline_FINAL_FreeStack.pdf
"""
import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

GOLD_CONTAINMENT = 0.7
ROOT = Path(__file__).resolve().parent.parent


def tokens(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def cited_lines(ref: str, md_lines: list) -> list:
    out = []
    for a, b in re.findall(r"(\d+)(?:-(\d+))?", ref):
        a, b = int(a), int(b or a)
        out += [l for l in md_lines[a - 1:b] if len(tokens(l)) >= 3]
    return out


def is_gold(chunk_text: str, lines: list) -> bool:
    have = set(tokens(chunk_text))
    for line in lines:
        want = set(tokens(line))
        if want and len(want & have) / len(want) >= GOLD_CONTAINMENT:
            return True
    return False


def ingest(pdf: Path) -> dict:
    from backend.ingestion import jobs

    job, duplicate = jobs.submit_upload(pdf.name, "application/pdf", pdf.read_bytes())
    if job["status"] not in ("succeeded", "failed"):
        job = jobs.process_job(job["job_id"])
    job = jobs.get_job(job["job_id"])
    return {"duplicate_upload": duplicate, **{k: job.get(k) for k in
            ("job_id", "status", "chunks_indexed", "table_chunks", "visual_chunks", "error", "duration_ms")}}


def all_indexed_texts() -> list:
    from backend.retrieval.sparse import BM25Store

    store = BM25Store.get_instance()
    corpus = getattr(store, "corpus", None)
    if corpus is None and hasattr(store, "_corpus"):
        corpus = store._corpus()
    return [c["text"] for c in (corpus or [])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=ROOT / "eval/datasets/freestack.json")
    ap.add_argument("--md", type=Path, default=ROOT / "docs" / "RAG_Pipeline_FINAL_FreeStack.md")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--skip-answers", action="store_true")
    ap.add_argument("--resume", type=Path, help="earlier results file: reuse its successful answers")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    from backend.retrieval.fusion import hybrid_search
    from backend.retrieval.agent import agentic_query

    started = datetime.now(timezone.utc)
    out = args.out or ROOT / f"eval/results/freestack-{started:%Y%m%dT%H%M%SZ}.json"
    data = json.loads(args.dataset.read_text())
    md_lines = args.md.read_text(encoding="utf-8").splitlines()
    k = args.top_k

    ingestion = ingest(args.pdf)
    print("ingestion:", ingestion, flush=True)
    if ingestion["status"] != "succeeded":
        print("ingestion failed; aborting", file=sys.stderr)
        return 1
    corpus = all_indexed_texts()

    previous = {}
    if args.resume:
        previous = {r["id"]: r for r in json.loads(args.resume.read_text())["items"] if "answer" in r}
        print(f"resuming: {len(previous)} answers reused from {args.resume.name}", flush=True)
    records = []
    for item in data["items"]:
        lines = cited_lines(item["ref"], md_lines)
        rec = {"id": item["id"], "question": item["question"], "expected_answer": item["expected_answer"],
               "ref": item["ref"], "gold_in_index": any(is_gold(t, lines) for t in corpus)}

        t0 = time.perf_counter()
        hits = hybrid_search(item["question"], k)["chunks"]
        rec["retrieval_ms"] = int((time.perf_counter() - t0) * 1000)
        ranked = [h for h in hits if h.get("metadata", {}).get("chunk_type") != "graph"][:k]
        rec["retrieved_ids"] = [h["id"] for h in ranked]
        rec["first_gold_rank"] = next((i + 1 for i, h in enumerate(ranked) if is_gold(h["text"], lines)), None)

        if item["id"] in previous:
            old = previous[item["id"]]
            rec.update({k: old[k] for k in ("answer", "attempts", "answer_ms", "contexts")}, answer_reused=True)
        elif not args.skip_answers:
            try:
                t0 = time.perf_counter()
                res = agentic_query(item["question"], k)
                rec.update(answer=res["answer"], attempts=res["attempts"],
                           answer_ms=int((time.perf_counter() - t0) * 1000),
                           contexts=[c["text"] for c in res["chunks"]])
            except Exception as exc:  # record, don't invent
                rec["answer_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        records.append(rec)
        print(f"#{rec['id']:>2} gold_rank={rec['first_gold_rank']} gold_in_index={rec['gold_in_index']} "
              f"attempts={rec.get('attempts')} err={rec.get('answer_error')}", flush=True)

    scored = [r for r in records if r["gold_in_index"]]
    ranks = [r["first_gold_rank"] for r in scored]
    n = len(scored)
    retrieval = {
        "top_k": k,
        "gold_rule": f"chunk contains >= {GOLD_CONTAINMENT:.0%} of the word tokens of a cited source line",
        "items_total": len(records),
        "items_scored": n,
        "items_without_gold_in_index": [r["id"] for r in records if not r["gold_in_index"]],
        "hit@1": sum(1 for r in ranks if r == 1) / n if n else None,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n if n else None,
        f"hit@{k}": sum(1 for r in ranks if r) / n if n else None,
        f"mrr@{k}": sum(1 / r for r in ranks if r) / n if n else None,
        "retrieval_ms_median": statistics.median(r["retrieval_ms"] for r in records),
    }
    answered = [r for r in records if "answer" in r]
    answers = {
        "items_answered": len(answered),
        "items_failed": [r["id"] for r in records if "answer_error" in r],
        "mean_attempts": statistics.mean(r["attempts"] for r in answered) if answered else None,
        "answer_ms_median": statistics.median(r["answer_ms"] for r in answered) if answered else None,
    }
    result = {"run_started_utc": started.isoformat(), "dataset": str(args.dataset.relative_to(ROOT)),
              "pdf": args.pdf.name, "ingestion": ingestion, "retrieval": retrieval, "answers": answers,
              "items": records}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({"retrieval": retrieval, "answers": answers}, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
