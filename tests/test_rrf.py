"""Tests for reciprocal rank fusion."""

from src.retrieval.rrf import reciprocal_rank_fusion


def _chunk(chunk_id: str, source_url: str) -> dict:
    return {"chunk_id": chunk_id, "source_url": source_url, "text": source_url}


def test_rrf_prefers_items_in_both_lists():
    vector = [_chunk("a", "https://a.com"), _chunk("b", "https://b.com")]
    bm25 = [_chunk("b", "https://b.com"), _chunk("c", "https://c.com")]

    fused = reciprocal_rank_fusion([vector, bm25], top_k=3)

    assert [c["chunk_id"] for c in fused] == ["b", "a", "c"]
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]


def test_rrf_empty_lists():
    assert reciprocal_rank_fusion([], top_k=5) == []
    assert reciprocal_rank_fusion([[]], top_k=5) == []
