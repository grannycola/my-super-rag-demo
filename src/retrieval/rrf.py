"""Reciprocal Rank Fusion for combining ranked retrieval lists."""

from __future__ import annotations

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict]:
    """Merge ranked chunk lists with RRF; higher score is better."""
    if not ranked_lists:
        return []

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, dict] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            chunk_id = chunk.get("chunk_id") or chunk.get("metadata", {}).get("chunk_id")
            if not chunk_id:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if chunk_id not in chunks_by_id:
                chunks_by_id[chunk_id] = chunk

    if not scores:
        return []

    fused_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    fused: list[dict] = []
    for chunk_id in fused_ids:
        item = dict(chunks_by_id[chunk_id])
        item["score"] = scores[chunk_id]
        item["rrf_score"] = scores[chunk_id]
        fused.append(item)
    return fused
