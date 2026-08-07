"""Tests for BM25 tokenization."""

from src.retrieval.bm25 import tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello RAG-2024!") == ["hello", "rag", "2024"]


def test_tokenize_empty():
    assert tokenize("") == []
