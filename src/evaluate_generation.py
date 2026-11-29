"""Evaluate generated-answer faithfulness against retrieved context."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import Config, get_config
from src.evaluate_retrieval import load_questions
from src.evaluation.metrics import (
    check_keywords,
    chunk_texts,
    citation_grounding,
    evidence_in_context,
    ngram_precision,
    sentence_faithfulness,
    token_support,
)
from src.generate import generate_answer
from src.retrieve import retrieve

REPORT_FILENAME = "generation_eval.json"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_generation(
    questions_path: Path | None = None,
    split: str | None = "test",
    top_k: int | None = None,
    rerank: bool = True,
    config: Config | None = None,
) -> dict:
    config = config or get_config()
    top_k = top_k or config.rerank_top_k
    questions = load_questions(questions_path or config.eval_questions_path, split=split)

    results: list[dict] = []
    for item in questions:
        question = item["question"]
        chunks = retrieve(
            question,
            top_k=config.retrieval_top_k if rerank else top_k,
            rerank=rerank,
            config=config,
        )
        contexts = chunk_texts(chunks, top_k)
        generated = generate_answer(question, chunks, config=config)
        answer = generated.get("answer", "")
        gold = item.get("reference_answer") or ""
        keywords = item.get("expected_keywords") or []
        keyword_check = check_keywords(answer, keywords) if keywords else None

        results.append(
            {
                "id": item.get("id"),
                "question": question,
                "split": item.get("split"),
                "difficulty": item.get("difficulty"),
                "faithfulness": token_support(answer, contexts),
                "faithfulness_bigram": ngram_precision(answer, contexts, n=2),
                "token_support": token_support(answer, contexts),
                "sentence_faithfulness": sentence_faithfulness(answer, contexts),
                "context_recall": token_support(gold, contexts) if gold else None,
                "evidence_in_context": evidence_in_context(
                    item.get("evidence_quote", ""),
                    contexts,
                ),
                "citation_grounding": citation_grounding(answer, chunks[:top_k]),
                "keyword_pass": None if keyword_check is None else keyword_check["passed"],
                "refused": generated.get("refused", False),
                "citations": len(generated.get("citations") or []),
            }
        )

    faithfulness_scores = [row["faithfulness"] for row in results]
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_split": split or "all",
        "evaluated_queries": len(results),
        "top_k": top_k,
        "rerank": rerank,
        "method": "lexical_unigram_precision",
        "faithfulness": _mean(faithfulness_scores),
        "faithfulness_bigram": _mean(
            [row["faithfulness_bigram"] for row in results if row.get("faithfulness_bigram") is not None]
        ),
        "token_support": _mean([row["token_support"] for row in results]),
        "context_recall": _mean(
            [row["context_recall"] for row in results if row["context_recall"] is not None]
        ),
        "evidence_in_context_rate": _mean(
            [1.0 if row["evidence_in_context"] else 0.0 for row in results]
        ),
        "citation_grounding": _mean(
            [row["citation_grounding"] for row in results if row["citation_grounding"] is not None]
        ),
        "keyword_pass_rate": _mean(
            [1.0 if row["keyword_pass"] else 0.0 for row in results if row["keyword_pass"] is not None]
        ),
        "results": results,
    }
    return report


def save_generation_report(report: dict, config: Config | None = None) -> Path:
    config = config or get_config()
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    path = config.reports_dir / REPORT_FILENAME
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    split = None if args.split in {"", "all"} else args.split
    report = evaluate_generation(split=split, top_k=args.top_k, rerank=not args.no_rerank)
    path = save_generation_report(report)
    faithfulness = report.get("faithfulness")
    print(
        f"Wrote {path} (faithfulness="
        f"{faithfulness:.0%} over {report['evaluated_queries']} {report['dataset_split']} queries)"
        if faithfulness is not None
        else f"Wrote {path}"
    )


if __name__ == "__main__":
    main()
