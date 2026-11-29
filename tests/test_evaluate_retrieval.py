"""Tests for retrieval evaluation script."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.evaluate_retrieval import (
    ABLATION_CONFIGS,
    COMPARISON_MARKDOWN_FILENAME,
    MARKDOWN_REPORT_FILENAME,
    REPORT_FILENAME,
    evaluate_retrieval,
    load_questions,
    render_ablation_lines,
    render_markdown_report,
    run_ablation,
    save_markdown_report,
    save_report,
)


def _write_split_questions(path: Path) -> None:
    rows = [
        {"id": "d1", "question": "dev one", "expected_source_url": "https://a.com", "split": "dev"},
        {"id": "d2", "question": "dev two", "expected_source_url": "https://b.com", "split": "dev"},
        {"id": "t1", "question": "test one", "expected_source_url": "https://a.com", "split": "test"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_load_questions(tmp_path: Path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        '{"id": "q1", "question": "test?", "expected_source_url": "https://a.com"}\n',
        encoding="utf-8",
    )
    questions = load_questions(path)
    assert len(questions) == 1
    assert questions[0]["id"] == "q1"


def test_evaluate_retrieval_with_mock(tmp_path: Path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "q1",
                "question": "What is RAG?",
                "expected_source_url": "https://expected.com",
                "difficulty": "easy",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    mock_chunks = [
        {"source_url": "https://other.com", "text": "other"},
        {"source_url": "https://expected.com", "text": "target"},
    ]

    with patch("src.evaluate_retrieval.retrieve", return_value=mock_chunks):
        report = evaluate_retrieval(questions_path=path, top_k=5)

    assert report["total"] == 1
    assert report["top_k"] == 5
    assert report["hits"] == 1
    assert report["hit_rate"] == 1.0
    assert report["hit_rates"] == {"1": 0.0, "3": 1.0, "5": 1.0}
    assert report["mrr_at_k"] == 0.5
    assert report["ndcg_at_k"] > 0.6
    assert report["source_diversity_at_k"] == 1.0
    assert report["duplicate_rate_at_k"] == 0.0
    assert report["difficulty_breakdown"]["easy"]["hit_rate"] == 1.0
    assert report["results"][0]["found"] is True
    assert report["results"][0]["expected_rank"] == 2
    assert report["results"][0]["unique_sources"] == 2
    assert report["results"][0]["retrieved_urls"] == [
        "https://other.com",
        "https://expected.com",
    ]


def test_evaluate_retrieval_uses_candidate_pool_before_rerank(tmp_path: Path):
    from src.config import get_config

    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "q1",
                "question": "What is RAG?",
                "expected_source_url": "https://expected.com",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = get_config()
    chunks = [{"source_url": "https://expected.com", "text": "target"}]

    with patch("src.evaluate_retrieval.retrieve", return_value=chunks) as mock_retrieve:
        report = evaluate_retrieval(
            questions_path=path,
            top_k=config.rerank_top_k,
            mode="hybrid",
            rerank=True,
            config=config,
        )

    mock_retrieve.assert_called_once_with(
        "What is RAG?",
        top_k=config.retrieval_top_k,
        rerank=True,
        mode="hybrid",
        config=config,
    )
    assert report["rerank"] is True
    assert report["candidate_k"] == config.retrieval_top_k
    assert report["top_k"] == config.rerank_top_k


def test_rerank_rejects_cutoff_larger_than_reranker_output():
    from src.config import get_config

    config = get_config()
    with pytest.raises(ValueError, match="exceeds configured rerank_top_k"):
        evaluate_retrieval(
            top_k=config.rerank_top_k + 1,
            rerank=True,
            config=config,
        )


def test_save_report(tmp_path: Path):
    import os

    from src.config import get_config

    os.environ["REPORTS_DIR"] = str(tmp_path / "reports")
    config = get_config()
    report = {"total": 0, "hits": 0, "hit_rate": 0.0, "results": []}
    path = save_report(report, config)
    assert path.exists()
    assert path.name == REPORT_FILENAME


def test_render_and_save_markdown_report(tmp_path: Path):
    import os

    from src.config import get_config

    os.environ["REPORTS_DIR"] = str(tmp_path / "reports")
    config = get_config()
    report = {
        "evaluated_at": "2026-09-05T20:54:51+00:00",
        "total": 1,
        "evaluated_queries": 1,
        "top_k": 5,
        "hits": 1,
        "hit_rate": 1.0,
        "hit_rates": {"1": 1.0, "3": 1.0, "5": 1.0},
        "mrr_at_k": 1.0,
        "ndcg_at_k": 1.0,
        "source_diversity_at_k": 0.8,
        "duplicate_rate_at_k": 0.2,
        "difficulty_breakdown": {
            "easy": {"hits": 1, "total": 1, "hit_rate": 1.0}
        },
        "mode": "hybrid",
        "rerank": False,
        "embedding_provider": "bge-small",
        "vector_store": "chroma",
        "results": [
            {
                "id": "q1",
                "difficulty": "easy",
                "question": "What is RAG?",
                "found": True,
                "expected_rank": 1,
                "unique_sources": 4,
                "retrieved_urls": ["https://expected.com"] * 5,
            }
        ],
    }

    markdown = render_markdown_report(report)
    assert "# Retrieval Evaluation Report" in markdown
    assert "| Hit@5 | 100% (1/1)" in markdown
    assert "| q1 | Easy | Hit | 1 | 4/5 | What is RAG? |" in markdown

    path = save_markdown_report(report, config)
    assert path.name == MARKDOWN_REPORT_FILENAME
    assert path.read_text(encoding="utf-8") == markdown


def test_render_comparison_markdown():
    report = {
        "top_k": 5,
        "comparison": {
            "hybrid": {
                "hits": 6,
                "total": 10,
                "hit_rate": 0.6,
                "mrr_at_k": 0.5,
                "ndcg_at_k": 0.53,
            }
        },
    }
    markdown = render_markdown_report(report)
    assert "# Retrieval Mode Comparison" in markdown
    assert "| hybrid | 6 | 10 | 60% | 0.50 | 0.53 |" in markdown
    assert COMPARISON_MARKDOWN_FILENAME == "retrieval_comparison.md"


def test_load_questions_filters_split(tmp_path: Path):
    path = tmp_path / "questions.jsonl"
    _write_split_questions(path)
    assert [q["id"] for q in load_questions(path, split="test")] == ["t1"]
    assert [q["id"] for q in load_questions(path, split="dev")] == ["d1", "d2"]
    assert len(load_questions(path, split="all")) == 3
    assert len(load_questions(path)) == 3


def test_evaluate_retrieval_reports_split_breakdown(tmp_path: Path):
    path = tmp_path / "questions.jsonl"
    _write_split_questions(path)
    # Every query returns a.com first: d1 and t1 hit at rank 1, d2 misses.
    chunks = [{"source_url": "https://a.com", "text": "a"}]

    with patch("src.evaluate_retrieval.retrieve", return_value=chunks):
        report = evaluate_retrieval(questions_path=path, top_k=5)

    assert report["dataset_split"] == "all"
    assert list(report["split_breakdown"]) == ["test", "dev"]
    assert report["split_breakdown"]["test"]["hit_rate"] == 1.0
    assert report["split_breakdown"]["test"]["evaluated_queries"] == 1
    assert report["split_breakdown"]["dev"]["hit_rate"] == 0.5
    assert report["split_breakdown"]["dev"]["mrr_at_k"] == 0.5
    assert report["results"][2]["split"] == "test"
    assert report["results"][0]["latency_ms"] >= 0
    assert report["latency_ms"]["p50"] is not None


def test_evaluate_retrieval_scores_only_requested_split(tmp_path: Path):
    path = tmp_path / "questions.jsonl"
    _write_split_questions(path)
    chunks = [{"source_url": "https://a.com", "text": "a"}]

    with patch("src.evaluate_retrieval.retrieve", return_value=chunks) as mock_retrieve:
        report = evaluate_retrieval(questions_path=path, top_k=5, split="test")

    assert mock_retrieve.call_count == 1
    assert report["dataset_split"] == "test"
    assert report["total"] == 1
    assert report["hit_rate"] == 1.0


def test_run_ablation_returns_production_report_with_table(tmp_path: Path):
    from src.config import get_config

    path = tmp_path / "questions.jsonl"
    _write_split_questions(path)
    config = get_config()

    def fake_retrieve(question, top_k, rerank, mode, config):
        # Pretend reranking fixes the dev miss, so the ablation shows a gain.
        if rerank or question != "dev two":
            url = "https://b.com" if question == "dev two" else "https://a.com"
            return [{"source_url": url, "text": "x"}]
        return [{"source_url": "https://other.com", "text": "x"}]

    with patch("src.evaluate_retrieval.retrieve", side_effect=fake_retrieve):
        report = run_ablation(questions_path=path, top_k=config.rerank_top_k, config=config)

    assert report["mode"] == "hybrid"
    assert report["rerank"] is True
    assert report["hit_rate"] == 1.0
    rows = {row["name"]: row for row in report["ablation"]["configs"]}
    assert list(rows) == [spec["name"] for spec in ABLATION_CONFIGS]
    assert rows["hybrid"]["by_split"]["all"]["hit_rate"] == pytest.approx(2 / 3)
    assert rows["hybrid"]["by_split"]["dev"]["hit_rate"] == 0.5
    assert rows["hybrid_rerank"]["by_split"]["test"]["hit_rate"] == 1.0

    markdown = "\n".join(render_ablation_lines(report["ablation"]))
    assert "**Hybrid RRF + rerank** (production)" in markdown
    assert "| BM25 | 100% | 100% | 1.00 | 67% | 0.67 |" in markdown

    full = render_markdown_report(report)
    assert "## Dev vs held-out test" in full
    assert "## Ablation" in full
