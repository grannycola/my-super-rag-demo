"""Tests for evaluation metrics."""

import pytest

from src.evaluation.metrics import (
    check_keywords,
    check_source_in_top_k,
    ndcg_at_k,
    normalize_doc_url,
    rank_of_expected,
    recall_at_k,
    reciprocal_rank_at_k,
    source_diversity_at_k,
)


def test_check_source_in_top_k():
    chunks = [
        {"source_url": "https://a.com"},
        {"source_url": "https://b.com"},
        {"source_url": "https://c.com"},
    ]
    assert check_source_in_top_k(chunks, "https://c.com", top_k=2) is False
    assert check_source_in_top_k(chunks, "https://b.com", top_k=2) is True


def test_check_source_in_top_k_normalizes_md_suffix():
    chunks = [{"source_url": "https://docs.langchain.com/langsmith/evaluate-rag-tutorial.md"}]
    expected = "https://docs.langchain.com/langsmith/evaluate-rag-tutorial"
    assert check_source_in_top_k(chunks, expected, top_k=1) is True


def test_normalize_doc_url():
    assert normalize_doc_url("https://Example.com/page.md/") == "https://example.com/page"


def test_check_keywords():
    result = check_keywords("Use a retriever for retrieval tasks", ["retriever", "missing"])
    assert "retriever" in result["matched"]
    assert "missing" in result["missing"]
    assert result["passed"] is False


def test_recall_at_k():
    chunks = [{"source_url": "https://expected.com"}]
    assert recall_at_k(chunks, "https://expected.com", k=5) == 1.0
    assert recall_at_k(chunks, "https://other.com", k=5) == 0.0


def test_rank_metrics():
    chunks = [
        {"source_url": "https://other.com"},
        {"source_url": "https://expected.com"},
    ]
    assert rank_of_expected(chunks, "https://expected.com", top_k=2) == 2
    assert rank_of_expected(chunks, "https://missing.com", top_k=2) is None
    assert reciprocal_rank_at_k(chunks, "https://expected.com", k=2) == 0.5
    assert ndcg_at_k(chunks, "https://expected.com", k=2) == pytest.approx(0.63093)


def test_source_diversity_at_k():
    chunks = [
        {"source_url": "https://a.com/page.md"},
        {"source_url": "https://a.com/page"},
        {"source_url": "https://b.com/page"},
    ]
    assert source_diversity_at_k(chunks, k=3) == 2 / 3
    assert source_diversity_at_k([], k=3) == 0.0


def test_sentence_faithfulness_uses_retrieved_context():
    from src.evaluation.metrics import citation_grounding, ngram_precision, token_support

    contexts = [
        "LangSmith traces capture every step from request inputs to the final output."
    ]
    faithful = "Traces capture every step from the request inputs to the output."
    unfaithful = "The system stores passwords in plaintext on disk."
    assert ngram_precision(faithful, contexts, n=2) > 0.7
    assert ngram_precision(unfaithful, contexts, n=2) == 0.0
    assert token_support(faithful, contexts) > token_support(unfaithful, contexts)
    assert citation_grounding("See [1] and [9].", [{"rank": 1}]) == 0.5
