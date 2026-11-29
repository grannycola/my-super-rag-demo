"""Evaluate retrieval: question → retrieve top_k → check expected_source_url → report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import Config, get_config
from src.evaluation.metrics import (
    ndcg_at_k,
    normalize_doc_url,
    rank_of_expected,
    resolve_chunk_source_url,
)
from src.retrieval.hybrid import RetrievalMode
from src.retrieve import retrieve

REPORT_FILENAME = "retrieval_eval.json"
MARKDOWN_REPORT_FILENAME = "retrieval_eval.md"
COMPARISON_FILENAME = "retrieval_comparison.json"
COMPARISON_MARKDOWN_FILENAME = "retrieval_comparison.md"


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
    rerank: bool = False,
    config: Config | None = None,
) -> dict:
    config = config or get_config()
    top_k = top_k or (config.rerank_top_k if rerank else config.retrieval_top_k)
    if rerank and top_k > config.rerank_top_k:
        raise ValueError(
            f"top_k={top_k} exceeds configured rerank_top_k={config.rerank_top_k}"
        )
    path = questions_path or config.eval_questions_path
    questions = load_questions(path)

    results: list[dict] = []
    hits = 0
    evaluated = 0
    reciprocal_rank_sum = 0.0
    ndcg_sum = 0.0
    retrieved_count = 0
    unique_source_count = 0
    ranks: list[int | None] = []
    difficulty_breakdown: dict[str, dict[str, int | float]] = {}

    for item in questions:
        question = item["question"]
        expected_url = item.get("expected_source_url", "")
        difficulty = item.get("difficulty", "unspecified")

        chunks = retrieve(
            question,
            top_k=config.retrieval_top_k if rerank else top_k,
            rerank=rerank,
            mode=mode,
            config=config,
        )
        retrieved_urls = [resolve_chunk_source_url(c) for c in chunks[:top_k]]
        rank = rank_of_expected(chunks, expected_url, top_k)
        found = rank is not None if expected_url else None
        normalized_sources = {
            normalize_doc_url(url)
            for url in retrieved_urls
            if url
        }
        result_unique_sources = len(normalized_sources)
        result_duplicate_count = len(retrieved_urls) - result_unique_sources

        retrieved_count += len(retrieved_urls)
        unique_source_count += result_unique_sources

        if expected_url:
            evaluated += 1
            ranks.append(rank)
            reciprocal_rank_sum += 1.0 / rank if rank is not None else 0.0
            ndcg_sum += ndcg_at_k(chunks, expected_url, top_k)

            difficulty_stats = difficulty_breakdown.setdefault(
                difficulty,
                {"hits": 0, "total": 0},
            )
            difficulty_stats["total"] += 1
            if found:
                hits += 1
                difficulty_stats["hits"] += 1

        results.append(
            {
                "id": item.get("id"),
                "question": question,
                "expected_source_url": expected_url,
                "found": found,
                "expected_rank": rank,
                "difficulty": difficulty,
                "unique_sources": result_unique_sources,
                "duplicate_count": result_duplicate_count,
                "retrieved_urls": retrieved_urls,
            }
        )

    total = len(results)
    hit_ks = sorted({k for k in (1, 3, 5, 10, top_k) if k <= top_k})
    hit_rates = {
        str(k): (
            sum(rank is not None and rank <= k for rank in ranks) / evaluated
            if evaluated
            else 0.0
        )
        for k in hit_ks
    }
    for stats in difficulty_breakdown.values():
        stats["hit_rate"] = (
            stats["hits"] / stats["total"]
            if stats["total"]
            else 0.0
        )

    effective_mode: RetrievalMode
    if mode is not None:
        effective_mode = mode
    elif config.use_hybrid:
        effective_mode = "hybrid"
    elif config.use_bm25:
        effective_mode = "bm25"
    else:
        effective_mode = "vector"

    source_diversity = (
        unique_source_count / retrieved_count
        if retrieved_count
        else 0.0
    )
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "evaluated_queries": evaluated,
        "top_k": top_k,
        "hits": hits,
        "hit_rate": hits / evaluated if evaluated else 0.0,
        "hit_rates": hit_rates,
        "mrr_at_k": reciprocal_rank_sum / evaluated if evaluated else 0.0,
        "ndcg_at_k": ndcg_sum / evaluated if evaluated else 0.0,
        "source_diversity_at_k": source_diversity,
        "duplicate_rate_at_k": 1.0 - source_diversity if retrieved_count else 0.0,
        "difficulty_breakdown": difficulty_breakdown,
        "mode": effective_mode,
        "rerank": rerank,
        "candidate_k": config.retrieval_top_k if rerank else top_k,
        "embedding_provider": config.embedding_provider,
        "vector_store": config.vector_store,
        "results": results,
    }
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
                "mrr_at_k": by_mode[mode]["mrr_at_k"],
                "ndcg_at_k": by_mode[mode]["ndcg_at_k"],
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


def _markdown_cell(value: object) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _format_percent(value: object) -> str:
    return f"{float(value or 0):.0%}"


def render_markdown_report(report: dict) -> str:
    """Render either a retrieval report or mode comparison as Markdown."""
    if "comparison" in report:
        return _render_comparison_markdown(report)
    return _render_retrieval_markdown(report)


def _render_retrieval_markdown(report: dict) -> str:
    top_k = int(report.get("top_k", 0))
    evaluated = int(report.get("evaluated_queries", report.get("total", 0)))
    hits = int(report.get("hits", 0))
    misses = max(0, evaluated - hits)
    mode = report.get("mode", "unknown")
    rerank = "on" if report.get("rerank") else "off"
    evaluated_at = report.get("evaluated_at", "not recorded")

    lines = [
        "# Retrieval Evaluation Report",
        "",
        f"_Evaluated at: {_markdown_cell(evaluated_at)}_",
        "",
        "## Run configuration",
        "",
        f"- **Mode:** `{_markdown_cell(mode)}`",
        f"- **Candidate pool:** `{int(report.get('candidate_k', top_k))}`",
        f"- **Top-k:** `{top_k}`",
        f"- **Reranking:** `{rerank}`",
        f"- **Embedding provider:** "
        f"`{_markdown_cell(report.get('embedding_provider', 'unknown'))}`",
        f"- **Vector store:** "
        f"`{_markdown_cell(report.get('vector_store', 'unknown'))}`",
        f"- **Labeled queries:** `{evaluated}`",
        "",
        "## Summary",
        "",
        "| Metric | Value | Meaning |",
        "|---|---:|---|",
        (
            f"| Hit@{top_k} | {_format_percent(report.get('hit_rate'))} "
            f"({hits}/{evaluated}) | Expected source appears in top-{top_k} |"
        ),
        (
            f"| MRR@{top_k} | {float(report.get('mrr_at_k', 0)):.2f} "
            "| Rewards the first relevant source appearing near rank #1 |"
        ),
        (
            f"| nDCG@{top_k} | {float(report.get('ndcg_at_k', 0)):.2f} "
            "| Ranking quality with stronger weight for top positions |"
        ),
        (
            f"| Source diversity | "
            f"{_format_percent(report.get('source_diversity_at_k'))} "
            "| Share of unique source URLs in retrieved results |"
        ),
        (
            f"| Duplicate rate | "
            f"{_format_percent(report.get('duplicate_rate_at_k'))} "
            "| Repeated source URLs occupying retrieval slots |"
        ),
        "",
        f"**Outcome:** {hits} hits and {misses} misses across {evaluated} labeled queries.",
        "",
        "## Hit rate by cutoff",
        "",
        "| Cutoff | Hit rate |",
        "|---:|---:|",
    ]

    for cutoff, value in sorted(
        report.get("hit_rates", {}).items(),
        key=lambda item: int(item[0]),
    ):
        lines.append(f"| Hit@{int(cutoff)} | {_format_percent(value)} |")

    lines.extend(
        [
            "",
            "## Performance by difficulty",
            "",
            "| Difficulty | Hits | Queries | Hit rate |",
            "|---|---:|---:|---:|",
        ]
    )
    difficulty_order = {"easy": 0, "medium": 1, "hard": 2}
    difficulty_items = sorted(
        report.get("difficulty_breakdown", {}).items(),
        key=lambda item: (difficulty_order.get(item[0], 99), item[0]),
    )
    for difficulty, stats in difficulty_items:
        lines.append(
            f"| {_markdown_cell(difficulty.title())} "
            f"| {int(stats.get('hits', 0))} "
            f"| {int(stats.get('total', 0))} "
            f"| {_format_percent(stats.get('hit_rate'))} |"
        )

    lines.extend(
        [
            "",
            "## Query-level results",
            "",
            "| ID | Difficulty | Result | Expected rank | Unique sources | Question |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for result in report.get("results", []):
        found = result.get("found")
        outcome = "Hit" if found is True else "Miss" if found is False else "Not evaluated"
        rank = result.get("expected_rank")
        retrieved_count = len(result.get("retrieved_urls", []))
        unique_sources = int(result.get("unique_sources", 0))
        lines.append(
            f"| {_markdown_cell(result.get('id', '—'))} "
            f"| {_markdown_cell(str(result.get('difficulty', 'unspecified')).title())} "
            f"| {outcome} "
            f"| {rank if rank is not None else '—'} "
            f"| {unique_sources}/{retrieved_count} "
            f"| {_markdown_cell(result.get('question', ''))} |"
        )

    missed_results = [
        result for result in report.get("results", [])
        if result.get("found") is False
    ]
    if missed_results:
        lines.extend(["", "## Missed queries", ""])
        for result in missed_results:
            lines.append(
                f"- **{_markdown_cell(result.get('id', 'query'))}:** "
                f"{_markdown_cell(result.get('question', ''))}  "
            )
            lines.append(
                f"  Expected: `{_markdown_cell(result.get('expected_source_url', ''))}`"
            )

    lines.extend(
        [
            "",
            "## Methodology and limitations",
            "",
            (
                f"- A hit requires the labeled source URL to appear in the first "
                f"{top_k} retrieved chunks."
            ),
            "- MRR and nDCG assume one labeled relevant source per question.",
            "- Source diversity is URL-level; multiple chunks from one page count as duplicates.",
            "- This is a retrieval-only evaluation; answer quality and faithfulness are not measured.",
            f"- Reranking was `{rerank}` for this run.",
            "- Small dataset slices should not be treated as statistically stable benchmarks.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_comparison_markdown(report: dict) -> str:
    top_k = int(report.get("top_k", 0))
    lines = [
        "# Retrieval Mode Comparison",
        "",
        f"Comparison at top-{top_k} with reranking disabled.",
        "",
        "| Mode | Hits | Queries | Hit rate | MRR | nDCG |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, stats in report.get("comparison", {}).items():
        lines.append(
            f"| {_markdown_cell(mode)} "
            f"| {int(stats.get('hits', 0))} "
            f"| {int(stats.get('total', 0))} "
            f"| {_format_percent(stats.get('hit_rate'))} "
            f"| {float(stats.get('mrr_at_k', 0)):.2f} "
            f"| {float(stats.get('ndcg_at_k', 0)):.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_markdown_report(
    report: dict,
    config: Config | None = None,
    filename: str = MARKDOWN_REPORT_FILENAME,
) -> Path:
    config = config or get_config()
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    path = config.reports_dir / filename
    path.write_text(render_markdown_report(report), encoding="utf-8")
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
        "--rerank",
        action="store_true",
        help="Retrieve RETRIEVAL_TOP_K candidates and rerank before evaluation",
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
            markdown_path = save_markdown_report(
                comparison,
                filename=COMPARISON_MARKDOWN_FILENAME,
            )
            print(f"Comparison saved to: {path}")
            print(f"Markdown comparison saved to: {markdown_path}")
        return

    report = evaluate_retrieval(
        questions_path=args.questions,
        top_k=args.top_k,
        mode=args.mode,
        rerank=args.rerank,
    )

    if args.no_save:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        path = save_report(report)
        markdown_path = save_markdown_report(report)
        mode_label = f", mode={report['mode']}" if "mode" in report else ""
        print(
            f"Retrieval eval: {report['hits']}/{report['total']} hits "
            f"(hit@{report['top_k']} = {report['hit_rate']:.2%}{mode_label})"
        )
        print(f"Report saved to: {path}")
        print(f"Markdown report saved to: {markdown_path}")


if __name__ == "__main__":
    main()
