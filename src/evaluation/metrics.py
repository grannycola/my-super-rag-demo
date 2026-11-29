"""Evaluation metrics."""

from __future__ import annotations

import math
import re

from src.loaders.url_manifest import resolve_source_url

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "with",
}


def normalize_doc_url(url: str) -> str:
    """Normalize documentation URLs for comparison."""
    normalized = url.strip().rstrip("/")
    if normalized.endswith(".md"):
        normalized = normalized[:-3]
    return normalized.lower()


def resolve_chunk_source_url(chunk: dict) -> str:
    source_url = chunk.get("source_url", "")
    if source_url.startswith("file://"):
        return resolve_source_url(source_url)
    return source_url


def check_source_in_top_k(chunks: list[dict], expected_source_url: str, top_k: int) -> bool:
    return rank_of_expected(chunks, expected_source_url, top_k) is not None


def rank_of_expected(
    chunks: list[dict],
    expected_source_url: str,
    top_k: int,
) -> int | None:
    """Return the one-based rank of the expected source, or None when absent."""
    if not expected_source_url:
        return None

    expected = normalize_doc_url(expected_source_url)
    for rank, chunk in enumerate(chunks[:top_k], start=1):
        resolved = resolve_chunk_source_url(chunk)
        if normalize_doc_url(resolved) == expected:
            return rank
    return None


def reciprocal_rank_at_k(
    chunks: list[dict],
    expected_source_url: str,
    k: int,
) -> float:
    """Return reciprocal rank for a query with one relevant source."""
    rank = rank_of_expected(chunks, expected_source_url, k)
    return 1.0 / rank if rank is not None else 0.0


def ndcg_at_k(
    chunks: list[dict],
    expected_source_url: str,
    k: int,
) -> float:
    """Return nDCG for binary relevance with one expected source."""
    rank = rank_of_expected(chunks, expected_source_url, k)
    return 1.0 / math.log2(rank + 1) if rank is not None else 0.0


def source_diversity_at_k(chunks: list[dict], k: int) -> float:
    """Return the share of unique source URLs among retrieved chunks."""
    selected = chunks[:k]
    if not selected:
        return 0.0

    sources: set[str] = set()
    for chunk in selected:
        source = resolve_chunk_source_url(chunk)
        if source:
            sources.add(normalize_doc_url(source))
    return len(sources) / len(selected)


def check_keywords(answer: str, expected_keywords: list[str]) -> dict:
    answer_lower = answer.lower()
    matched = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    return {
        "matched": matched,
        "missing": [kw for kw in expected_keywords if kw.lower() not in answer_lower],
        "passed": len(matched) == len(expected_keywords) if expected_keywords else True,
    }


def recall_at_k(chunks: list[dict], expected_source_url: str, k: int) -> float:
    return 1.0 if check_source_in_top_k(chunks, expected_source_url, k) else 0.0


def content_tokens(text: str) -> list[str]:
    """Return lowercase content tokens, skipping short stopwords."""
    tokens: list[str] = []
    for token in _TOKEN_RE.findall((text or "").lower()):
        if len(token) <= 1 or token in _STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def split_statements(text: str) -> list[str]:
    """Split an answer into statements for lexical faithfulness."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    parts = [part.strip() for part in _SENTENCE_RE.split(stripped) if part.strip()]
    return parts or [stripped]


def chunk_texts(chunks: list[dict], k: int | None = None) -> list[str]:
    selected = chunks if k is None else chunks[:k]
    texts: list[str] = []
    for chunk in selected:
        text = chunk.get("text") or chunk.get("snippet") or ""
        if text:
            texts.append(text)
    return texts


def token_support(answer: str, contexts: list[str]) -> float:
    """Share of answer content tokens that appear in retrieved context."""
    tokens = content_tokens(answer)
    if not tokens:
        return 1.0
    context_tokens = {token for text in contexts for token in content_tokens(text)}
    if not context_tokens:
        return 0.0
    return sum(token in context_tokens for token in tokens) / len(tokens)


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if n <= 1:
        return [(token,) for token in tokens]
    if len(tokens) < n:
        return []
    return [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]


def ngram_precision(answer: str, contexts: list[str], n: int = 2) -> float:
    """Share of answer n-grams that appear in retrieved context."""
    answer_grams = _ngrams(content_tokens(answer), n)
    if not answer_grams:
        return token_support(answer, contexts) if n > 1 else 1.0
    context_grams = {
        gram
        for text in contexts
        for gram in _ngrams(content_tokens(text), n)
    }
    if not context_grams:
        return 0.0
    return sum(gram in context_grams for gram in answer_grams) / len(answer_grams)


def sentence_faithfulness(
    answer: str,
    contexts: list[str],
    threshold: float = 0.75,
) -> float:
    """Share of answer sentences with high n-gram support from retrieved context."""
    statements = split_statements(answer)
    if not statements:
        return 1.0
    scored: list[float] = []
    for statement in statements:
        tokens = content_tokens(statement)
        if len(tokens) < 4:
            continue
        scored.append(ngram_precision(statement, contexts, n=2))
    if not scored:
        return ngram_precision(answer, contexts, n=2)
    return sum(score >= threshold for score in scored) / len(scored)


def evidence_in_context(evidence_quote: str, contexts: list[str]) -> bool:
    quote = (evidence_quote or "").strip()
    if not quote:
        return False
    return any(quote in text for text in contexts)


def citation_grounding(answer: str, chunks: list[dict]) -> float | None:
    """Share of [n] citations that point at a retrieved chunk. None if unused."""
    cited = set(re.findall(r"\[(\d+)\]", answer or ""))
    if not cited:
        return None
    valid = {
        str(chunk.get("rank") or index)
        for index, chunk in enumerate(chunks, start=1)
    }
    return sum(item in valid for item in cited) / len(cited)
