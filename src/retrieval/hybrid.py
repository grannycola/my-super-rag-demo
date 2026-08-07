"""Hybrid retrieval: vector, BM25, and RRF fusion."""

from __future__ import annotations

from typing import Literal

from src.config import Config, get_config
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.rrf import reciprocal_rank_fusion
from src.retrieval.vector import VectorRetriever

RetrievalMode = Literal["vector", "bm25", "hybrid"]


class HybridRetriever:
    """Retrieve chunks via vector search, BM25, or hybrid RRF."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self.vector_retriever = VectorRetriever(self.config)
        self._bm25_retriever: BM25Retriever | None = None

    def _bm25(self) -> BM25Retriever:
        if self._bm25_retriever is None:
            self._bm25_retriever = BM25Retriever(self.config)
        return self._bm25_retriever

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        mode: RetrievalMode | None = None,
    ) -> list[dict]:
        top_k = top_k or self.config.retrieval_top_k
        mode = self._resolve_mode(mode)

        if mode == "vector":
            return self.vector_retriever.retrieve(query, top_k=top_k, filters=filters)

        if mode == "bm25":
            return self._bm25().retrieve(query, top_k=top_k, filters=filters)

        candidate_k = max(top_k, self.config.retrieval_top_k)
        vector_results = self.vector_retriever.retrieve(
            query, top_k=candidate_k, filters=filters
        )
        bm25_results = self._bm25().retrieve(query, top_k=candidate_k, filters=filters)
        return reciprocal_rank_fusion(
            [vector_results, bm25_results],
            top_k=top_k,
        )

    def _resolve_mode(self, mode: RetrievalMode | None) -> RetrievalMode:
        if mode is not None:
            return mode
        if self.config.use_hybrid:
            return "hybrid"
        if self.config.use_bm25:
            return "bm25"
        return "vector"
