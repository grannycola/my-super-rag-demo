"""Tests for generation faithfulness evaluation."""

from unittest.mock import patch

from src.evaluate_generation import evaluate_generation


def test_evaluate_generation_scores_faithfulness(tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
            '{"id":"q1","question":"What is a trace?","reference_answer":"A trace captures every step.","evidence_quote":"A trace captures every step from the request inputs","expected_keywords":["trace","step"],"split":"test"}\n',
        encoding="utf-8",
    )
    chunks = [
        {
            "rank": 1,
            "text": "A trace captures every step from the request inputs to the final output.",
            "snippet": "A trace captures every step from the request inputs.",
        }
    ]
    generated = {
        "answer": "A trace captures every step from the request inputs. [1]",
        "citations": [{"citation_id": "[1]"}],
        "refused": False,
    }

    with (
        patch("src.evaluate_generation.retrieve", return_value=chunks),
        patch("src.evaluate_generation.generate_answer", return_value=generated),
    ):
        report = evaluate_generation(questions_path=questions, split="test", rerank=True)

    assert report["evaluated_queries"] == 1
    assert report["faithfulness"] > 0.7
    assert report["evidence_in_context_rate"] == 1.0
    assert report["results"][0]["citation_grounding"] == 1.0
