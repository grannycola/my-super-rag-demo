"""BM25 keyword retrieval over the processed chunk corpus."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.config import Config, get_config

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def chunks_path(config: Config) -> Path:
    return config.processed_data_dir / "chunks" / "chunks.jsonl"


def load_corpus_chunks(path: Path) -> list[dict]:
    chunks: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


# maxsize=1: when chunks.jsonl changes (new mtime) the stale index is evicted
# instead of lingering in memory next to the new one.
@lru_cache(maxsize=1)
def _cached_bm25_index(chunks_file: str, mtime_ns: int) -> tuple[BM25Okapi, tuple[dict, ...]]:
    del mtime_ns  # bust cache when file changes
    chunks = load_corpus_chunks(Path(chunks_file))
    if not chunks:
        raise FileNotFoundError(f"No chunks found in {chunks_file}")

    tokenized = [tokenize(chunk["text"]) for chunk in chunks]
    index = BM25Okapi(tokenized)
    return index, tuple(chunks)


class BM25Retriever:
    """Retrieve chunks via BM25 over chunks.jsonl."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self._path = chunks_path(self.config)
        if not self._path.exists():
            raise FileNotFoundError(
                f"BM25 corpus not found: {self._path}. Run chunking/embed first."
            )
        self._index, self._chunks = _cached_bm25_index(
            str(self._path),
            self._path.stat().st_mtime_ns,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> list[dict]:
        del filters  # BM25 index is in-memory; metadata filters not implemented yet
        top_k = top_k or self.config.retrieval_top_k
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results: list[dict] = []
        for idx in ranked_indices:
            raw = self._chunks[idx]
            results.append(
                {
                    "chunk_id": raw["chunk_id"],
                    "text": raw["text"],
                    "source_url": raw.get("source_url", ""),
                    "title": raw.get("title", ""),
                    "section": raw.get("section", ""),
                    "heading_path": " > ".join(raw.get("heading_path") or []),
                    "doc_type": raw.get("doc_type", ""),
                    "score": float(scores[idx]),
                    "metadata": raw,
                }
            )
        return results
