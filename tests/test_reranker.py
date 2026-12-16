"""Reranker weight-cloning fix.

safetensors hands back the cross-encoder weights as zero-copy views at a
2-byte-aligned offset; on Apple Silicon that produces NaN logits (or SIGBUS).
Reranker.__init__ clones every parameter into its own storage.
"""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

from backend.retrieval import reranker as reranker_mod  # noqa: E402

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class _FakeCrossEncoder:
    """Stands in for CrossEncoder: exposes .model like the real one."""

    def __init__(self, *args, **kwargs):
        self.model = torch.nn.Linear(4, 1)
        self.original_ptrs = [p.data_ptr() for p in self.model.parameters()]
        self.original_values = [p.detach().clone() for p in self.model.parameters()]


def test_every_parameter_gets_its_own_storage(monkeypatch):
    monkeypatch.setattr(__import__("sentence_transformers"), "CrossEncoder", _FakeCrossEncoder)
    r = reranker_mod.Reranker()
    params = list(r.model.model.parameters())

    assert params, "model has parameters"
    for p, ptr, original in zip(params, r.model.original_ptrs, r.model.original_values):
        assert p.data_ptr() != ptr, "parameter still shares the loaded buffer"
        assert torch.equal(p.detach(), original), "cloning must not change values"


def _model_is_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for filename in ("model.safetensors", "config.json"):
        if not isinstance(try_to_load_from_cache(MODEL_NAME, filename), str):
            return False
    return True


@pytest.mark.skipif(not _model_is_cached(), reason="cross-encoder not in local HF cache")
def test_real_cross_encoder_gives_finite_ordered_scores(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(reranker_mod, "DEVICE", "cpu")
    candidates = [
        {"text": "Bananas are rich in potassium."},
        {"text": "BM25 is a sparse lexical retrieval method based on term frequency."},
    ]
    out = reranker_mod.Reranker().rerank("What is BM25?", candidates, top_k=2)

    scores = [d["rerank_score"] for d in out]
    assert all(math.isfinite(s) for s in scores), scores
    assert out[0]["text"].startswith("BM25"), "relevant passage should rank first"
