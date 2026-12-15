"""Score a run_freestack.py results file with RAGAS.

Run it from a separate environment (ragas pulls in pyarrow, which needs
numpy 2, while the pipeline is pinned to numpy 1.26):

  pip install "ragas==0.4.4" langchain-google-genai python-dotenv
  python eval/ragas_score.py eval/results/freestack-<run>.json

Metrics: faithfulness, answer relevancy, context precision (with reference)
and context recall, judged by Gemini (--judge-model) with gemini-embedding-001
for answer relevancy. Per metric it reports the mean over items the judge
scored and the number it could not score (NaN); failed items are never
counted as zero or filled in.
"""
import argparse
import json
import math
import os
from pathlib import Path

from dotenv import dotenv_values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--judge-model", default="gemini-3.5-flash")
    ap.add_argument("--embed-model", default="models/gemini-embedding-001")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    key = os.environ.get("GEMINI_API_KEY") or dotenv_values(root / ".env").get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY not set (env or .env)")

    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    run = json.loads(args.results.read_text())
    items = [i for i in run["items"] if "answer" in i]
    if not items:
        raise SystemExit("no answered items in results file")

    dataset = EvaluationDataset.from_list([
        {"user_input": i["question"], "response": i["answer"],
         "retrieved_contexts": i["contexts"], "reference": i["expected_answer"]}
        for i in items
    ])
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=args.judge_model, google_api_key=key, temperature=0))
    emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model=args.embed_model, google_api_key=key))
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]

    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=emb,
                      run_config=RunConfig(max_workers=args.workers, max_retries=8, max_wait=90, timeout=180))
    df = result.to_pandas()
    metric_cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]

    summary = {}
    for col in metric_cols:
        vals = [float(v) for v in df[col]]
        ok = [v for v in vals if not math.isnan(v)]
        summary[col] = {"mean": sum(ok) / len(ok) if ok else None, "scored": len(ok), "not_scored": len(vals) - len(ok)}

    per_item = [{"id": i["id"], **{c: (None if math.isnan(float(df[c][n])) else float(df[c][n])) for c in metric_cols}}
                for n, i in enumerate(items)]
    out = args.results.with_name(args.results.stem + "-ragas.json")
    out.write_text(json.dumps({"source_results": args.results.name, "judge_model": args.judge_model,
                               "embed_model": args.embed_model, "items_in_run": len(run["items"]),
                               "items_answered": len(items), "summary": summary, "items": per_item}, indent=1))
    print(json.dumps(summary, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
