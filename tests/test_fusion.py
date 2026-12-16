import pytest

from backend.retrieval.fusion import reciprocal_rank_fusion


def hits(*ids):
    return [{"id": i, "text": f"text {i}", "metadata": {}} for i in ids]


def test_document_found_by_both_retrievers_ranks_first():
    fused = reciprocal_rank_fusion(hits("a", "b", "c"), hits("d", "c", "e"))

    assert fused[0]["id"] == "c"


def test_union_of_results_without_duplicates():
    fused = reciprocal_rank_fusion(hits("a", "b"), hits("b", "c"))

    assert sorted(h["id"] for h in fused) == ["a", "b", "c"]


def test_scores_follow_rrf_formula():
    # a: dense rank 1 -> 1/61.  b: dense rank 2 + sparse rank 1 -> 1/62 + 1/61.
    # c: sparse rank 2 -> 1/62.  So b > a > c.
    fused = reciprocal_rank_fusion(hits("a", "b"), hits("b", "c"), k=60)

    assert [h["id"] for h in fused] == ["b", "a", "c"]


def test_ties_keep_dense_first():
    # a and x both sit at rank 1 of a single list: equal scores; sort is stable.
    fused = reciprocal_rank_fusion(hits("a"), hits("x"))

    assert [h["id"] for h in fused] == ["a", "x"]


@pytest.mark.parametrize("dense,sparse", [([], []), (hits("a"), []), ([], hits("a"))])
def test_handles_empty_inputs(dense, sparse):
    fused = reciprocal_rank_fusion(dense, sparse)

    assert [h["id"] for h in fused] == [h["id"] for h in dense + sparse]


def test_dense_payload_is_kept_when_both_lists_return_same_id():
    dense = [{"id": "a", "text": "dense copy", "metadata": {}}]
    sparse = [{"id": "a", "text": "sparse copy", "metadata": {}}]

    assert reciprocal_rank_fusion(dense, sparse)[0]["text"] == "dense copy"
