"""Evaluate retrieval: question → retrieve top_k → check expected_source_url → report."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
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
ABLATION_FILENAME = "retrieval_ablation.json"
ABLATION_MARKDOWN_FILENAME = "retrieval_ablation.md"

SPLIT_ORDER = ("test", "dev")

# Each row adds one component, so the table shows what every stage buys.
ABLATION_CONFIGS: tuple[dict, ...] = (
    {"name": "vector", "label": "Vector (bge-small)", "mode": "vector", "rerank": False},
    {"name": "bm25", "label": "BM25", "mode": "bm25", "rerank": False},
    {"name": "hybrid", "label": "Hybrid RRF", "mode": "hybrid", "rerank": False},
    {"name": "vector_rerank", "label": "Vector + rerank", "mode": "vector", "rerank": True},
    {"name": "hybrid_rerank", "label": "Hybrid RRF + rerank", "mode": "hybrid", "rerank": True},
)
PRODUCTION_CONFIG = "hybrid_rerank"


def load_questions(path: Path, split: str | None = None) -> list[dict]:
    """Load labeled questions, optionally keeping only one dataset split."""
    questions: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    if split and split != "all":
        questions = [q for q in questions if q.get("split") == split]
    return questions


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def summarize_results(results: list[dict], top_k: int) -> dict:
    """Aggregate ranking metrics over per-query results (one relevant source each)."""
    labeled = [r for r in results if r.get("expected_source_url")]
    ranks = [r.get("expected_rank") for r in labeled]
    evaluated = len(labeled)
    hits = sum(rank is not None for rank in ranks)
    hit_ks = sorted({k for k in (1, 3, 5, 10, top_k) if k <= top_k})
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]

    def mean_over_queries(values: list[float]) -> float:
        return sum(values) / evaluated if evaluated else 0.0

    return {
        "evaluated_queries": evaluated,
        "hits": hits,
        "hit_rate": hits / evaluated if evaluated else 0.0,
        "hit_rates": {
            str(k): mean_over_queries([1.0 for rank in ranks if rank is not None and rank <= k])
            for k in hit_ks
        },
        "mrr_at_k": mean_over_queries([1.0 / rank for rank in ranks if rank is not None]),
        "ndcg_at_k": mean_over_queries(
            [1.0 / math.log2(rank + 1) for rank in ranks if rank is not None]
        ),
        "latency_ms": {
            "p50": statistics.median(latencies) if latencies else None,
            "p95": _percentile(latencies, 95),
        },
    }


def split_breakdown(results: list[dict], top_k: int) -> dict[str, dict]:
    """Metrics per dataset split, so held-out test is reported apart from dev."""
    splits = {r.get("split") for r in results if r.get("split")}
    ordered = [s for s in SPLIT_ORDER if s in splits] + sorted(splits - set(SPLIT_ORDER))
    return {
        name: summarize_results([r for r in results if r.get("split") == name], top_k)
        for name in ordered
    }


def evaluate_retrieval(
    questions_path: Path | None = None,
    top_k: int | None = None,
    mode: RetrievalMode | None = None,
    rerank: bool = False,
    config: Config | None = None,
    split: str | None = None,
    warmup: bool = False,
) -> dict:
    config = config or get_config()
    top_k = top_k or (config.rerank_top_k if rerank else config.retrieval_top_k)
    if rerank and top_k > config.rerank_top_k:
        raise ValueError(
            f"top_k={top_k} exceeds configured rerank_top_k={config.rerank_top_k}"
        )
    path = questions_path or config.eval_questions_path
    questions = load_questions(path, split=split)
    candidate_k = config.retrieval_top_k if rerank else top_k

    if warmup and questions:
        # Load models and indexes outside the timed loop so p50/p95 reflect warm queries.
        retrieve(
            questions[0]["question"],
            top_k=candidate_k,
            rerank=rerank,
            mode=mode,
            config=config,
        )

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

        started = time.perf_counter()
        chunks = retrieve(
            question,
            top_k=candidate_k,
            rerank=rerank,
            mode=mode,
            config=config,
        )
        latency_ms = (time.perf_counter() - started) * 1000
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
                "split": item.get("split"),
                "category": item.get("category"),
                "latency_ms": round(latency_ms, 1),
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
        "candidate_k": candidate_k,
        "embedding_provider": config.embedding_provider,
        "vector_store": config.vector_store,
        "dataset_split": split or "all",
        "latency_ms": summarize_results(results, top_k)["latency_ms"],
        "split_breakdown": split_breakdown(results, top_k),
        "results": results,
    }
    return report


def _ablation_row(spec: dict, report: dict) -> dict:
    top_k = report["top_k"]
    return {
        "name": spec["name"],
        "label": spec["label"],
        "mode": spec["mode"],
        "rerank": spec["rerank"],
        "candidate_k": report["candidate_k"],
        "by_split": {
            "all": summarize_results(report["results"], top_k),
            **report["split_breakdown"],
        },
    }


def run_ablation(
    questions_path: Path | None = None,
    top_k: int | None = None,
    config: Config | None = None,
) -> dict:
    """Evaluate every ablation config; return the production report with an ablation table.

    The production config (hybrid + rerank) keeps its full per-question results,
    so one run refreshes both the dashboard snapshot and the ablation table.
    """
    config = config or get_config()
    top_k = top_k or config.rerank_top_k
    rows: list[dict] = []
    production_report: dict | None = None
    for spec in ABLATION_CONFIGS:
        print(f"==> Ablation: {spec['label']}", flush=True)
        report = evaluate_retrieval(
            questions_path=questions_path,
            top_k=top_k,
            mode=spec["mode"],
            rerank=spec["rerank"],
            config=config,
            warmup=True,
        )
        rows.append(_ablation_row(spec, report))
        if spec["name"] == PRODUCTION_CONFIG:
            production_report = report

    if production_report is None:
        raise RuntimeError(f"Ablation configs must include {PRODUCTION_CONFIG!r}")
    production_report["ablation"] = {
        "top_k": top_k,
        "production": PRODUCTION_CONFIG,
        "configs": rows,
    }
    return production_report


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
    """Render a retrieval report, a mode comparison, or an ablation table as Markdown."""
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

    breakdown = report.get("split_breakdown") or {}
    if breakdown:
        lines.extend(
            [
                "",
                "## Dev vs held-out test",
                "",
                f"| Split | Queries | Hit@1 | Hit@{top_k} | MRR | nDCG |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for split_name, stats in breakdown.items():
            lines.append(_summary_row(split_name, stats, top_k))

    if report.get("ablation"):
        lines.extend(["", *render_ablation_lines(report["ablation"])])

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


def _summary_row(name: str, stats: dict, top_k: int) -> str:
    hit_rates = stats.get("hit_rates", {})
    return (
        f"| {_markdown_cell(name)} "
        f"| {int(stats.get('evaluated_queries', 0))} "
        f"| {_format_percent(hit_rates.get('1'))} "
        f"| {_format_percent(hit_rates.get(str(top_k), stats.get('hit_rate')))} "
        f"| {float(stats.get('mrr_at_k', 0)):.2f} "
        f"| {float(stats.get('ndcg_at_k', 0)):.2f} |"
    )


def _format_ms(value: object) -> str:
    return f"{float(value):.0f} ms" if isinstance(value, (int, float)) else "—"


def render_ablation_lines(ablation: dict) -> list[str]:
    """Markdown table: one row per retrieval config, test split first."""
    top_k = int(ablation.get("top_k", 5))
    lines = [
        "## Ablation",
        "",
        "Same labeled questions, one component added per row. "
        "Test = held-out questions that were not used for tuning.",
        "",
        f"| Config | Test Hit@1 | Test Hit@{top_k} | Test MRR | All Hit@{top_k} "
        "| All MRR | p50 latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ablation.get("configs", []):
        by_split = row.get("by_split", {})
        test = by_split.get("test", {})
        everything = by_split.get("all", {})
        label = row.get("label", row.get("name", "?"))
        if row.get("name") == ablation.get("production"):
            label = f"**{label}** (production)"
        lines.append(
            f"| {_markdown_cell(label)} "
            f"| {_format_percent(test.get('hit_rates', {}).get('1'))} "
            f"| {_format_percent(test.get('hit_rate'))} "
            f"| {float(test.get('mrr_at_k', 0)):.2f} "
            f"| {_format_percent(everything.get('hit_rate'))} "
            f"| {float(everything.get('mrr_at_k', 0)):.2f} "
            f"| {_format_ms(everything.get('latency_ms', {}).get('p50'))} |"
        )
    lines.append("")
    return lines


def save_ablation_markdown(report: dict, config: Config | None = None) -> Path:
    config = config or get_config()
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    path = config.reports_dir / ABLATION_MARKDOWN_FILENAME
    lines = render_ablation_lines(report["ablation"])
    lines[0] = "# Retrieval Ablation"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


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
        "--split",
        choices=["all", "dev", "test"],
        default="all",
        help="Dataset split to score (default: all; per-split metrics are always reported)",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Evaluate vector / BM25 / hybrid with and without rerank and save "
        "the production (hybrid + rerank) report with an ablation table",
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

    if args.ablation:
        report = run_ablation(questions_path=args.questions, top_k=args.top_k)
        if not args.no_save:
            save_report(report, filename=ABLATION_FILENAME)
            print(f"Ablation table saved to: {save_ablation_markdown(report)}")
    else:
        report = evaluate_retrieval(
            questions_path=args.questions,
            top_k=args.top_k,
            mode=args.mode,
            rerank=args.rerank,
            split=None if args.split == "all" else args.split,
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
