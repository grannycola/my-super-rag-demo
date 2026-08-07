"""Evaluate retrieval: question → retrieve top_k → check expected_source_url → report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import Config, get_config
from src.evaluation.metrics import check_source_in_top_k, resolve_chunk_source_url
from src.retrieval.hybrid import RetrievalMode
from src.retrieve import retrieve

REPORT_FILENAME = "retrieval_eval.json"
COMPARISON_FILENAME = "retrieval_comparison.json"


def load_questions(path: Path) -> list[dict]:
    questions: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def evaluate_retrieval(
    questions_path: Path | None = None,
    top_k: int | None = None,
    mode: RetrievalMode | None = None,
    config: Config | None = None,
) -> dict:
    config = config or get_config()
    top_k = top_k or config.retrieval_top_k
    path = questions_path or config.eval_questions_path
    questions = load_questions(path)

    results: list[dict] = []
    hits = 0

    for item in questions:
        question = item["question"]
        expected_url = item.get("expected_source_url", "")

        chunks = retrieve(
            question,
            top_k=top_k,
            rerank=False,
            mode=mode,
            config=config,
        )
        retrieved_urls = [resolve_chunk_source_url(c) for c in chunks[:top_k]]
        found = check_source_in_top_k(chunks, expected_url, top_k) if expected_url else False

        if found:
            hits += 1

        results.append(
            {
                "id": item.get("id"),
                "question": question,
                "expected_source_url": expected_url,
                "found": found,
                "retrieved_urls": retrieved_urls,
            }
        )

    total = len(results)
    report = {
        "total": total,
        "top_k": top_k,
        "hits": hits,
        "hit_rate": hits / total if total else 0.0,
        "results": results,
    }
    if mode is not None:
        report["mode"] = mode
    return report


def compare_retrieval_modes(
    questions_path: Path | None = None,
    top_k: int | None = None,
    config: Config | None = None,
) -> dict:
    modes: list[RetrievalMode] = ["vector", "bm25", "hybrid"]
    by_mode: dict[str, dict] = {}
    for mode in modes:
        by_mode[mode] = evaluate_retrieval(
            questions_path=questions_path,
            top_k=top_k,
            mode=mode,
            config=config,
        )

    return {
        "top_k": by_mode["vector"]["top_k"],
        "comparison": {
            mode: {
                "hits": by_mode[mode]["hits"],
                "total": by_mode[mode]["total"],
                "hit_rate": by_mode[mode]["hit_rate"],
            }
            for mode in modes
        },
        "modes": by_mode,
    }


def save_report(report: dict, config: Config | None = None, filename: str = REPORT_FILENAME) -> Path:
    config = config or get_config()
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    path = config.reports_dir / filename
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def print_comparison_summary(comparison: dict) -> None:
    top_k = comparison["top_k"]
    print(f"Retrieval comparison (Hit@{top_k}, rerank=off):")
    for mode, stats in comparison["comparison"].items():
        print(
            f"  {mode:>7}: {stats['hits']}/{stats['total']} "
            f"({stats['hit_rate']:.0%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Path to eval_questions.jsonl",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve (default: RETRIEVAL_TOP_K from config)",
    )
    parser.add_argument(
        "--mode",
        choices=["vector", "bm25", "hybrid"],
        default=None,
        help="Retrieval mode (default: vector or config flags)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run vector, BM25, and hybrid RRF and print comparison",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print report to stdout without saving",
    )
    args = parser.parse_args()

    if args.compare:
        comparison = compare_retrieval_modes(
            questions_path=args.questions,
            top_k=args.top_k,
        )
        print_comparison_summary(comparison)
        if not args.no_save:
            path = save_report(comparison, filename=COMPARISON_FILENAME)
            print(f"Comparison saved to: {path}")
        return

    report = evaluate_retrieval(
        questions_path=args.questions,
        top_k=args.top_k,
        mode=args.mode,
    )

    if args.no_save:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        path = save_report(report)
        mode_label = f", mode={report['mode']}" if "mode" in report else ""
        print(
            f"Retrieval eval: {report['hits']}/{report['total']} hits "
            f"(hit@{report['top_k']} = {report['hit_rate']:.2%}{mode_label})"
        )
        print(f"Report saved to: {path}")


if __name__ == "__main__":
    main()
