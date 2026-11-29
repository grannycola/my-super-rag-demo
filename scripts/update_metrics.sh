#!/usr/bin/env bash
# Run the retrieval ablation (vector / BM25 / hybrid, with and without rerank)
# and refresh frontend/metrics.json with the production config's results.
#
# Generation metrics (faithfulness, keyword pass rate, ...) already present in
# frontend/metrics.json are kept: they come from a separate, slower run of
#   python -m src.evaluate_generation --split test
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TOP_K="${1:-5}"

# ./reports is mounted into the api container at /app/reports, so files are
# exchanged through it in both the docker and the local case.
if docker compose ps api --status running -q 2>/dev/null | grep -q .; then
  PYTHON=(docker compose exec -T api python)
  REPORTS_IN_RUNTIME="/app/reports"
else
  PYTHON=(python)
  REPORTS_IN_RUNTIME="reports"
fi

echo "==> Running retrieval ablation (top_k=${TOP_K}); production config is hybrid + rerank..."
"${PYTHON[@]}" -m src.evaluate_retrieval --ablation --top-k "$TOP_K"

mkdir -p reports
if [[ -f frontend/metrics.json ]]; then
  cp frontend/metrics.json reports/.previous_metrics.json
else
  echo "{}" > reports/.previous_metrics.json
fi

"${PYTHON[@]}" - \
  "$REPORTS_IN_RUNTIME/retrieval_ablation.json" \
  "$REPORTS_IN_RUNTIME/.previous_metrics.json" \
  "$REPORTS_IN_RUNTIME/.metrics_snapshot.json" <<'PY'
import json
import sys

report_path, previous_path, out_path = sys.argv[1:4]
with open(report_path, encoding="utf-8") as file:
    report = json.load(file)
with open(previous_path, encoding="utf-8") as file:
    previous = json.load(file)

GENERATION_KEYS = (
    "faithfulness",
    "token_support",
    "faithfulness_bigram",
    "context_recall",
    "evidence_in_context_rate",
    "citation_grounding",
    "keyword_pass_rate",
    "faithfulness_method",
    "faithfulness_split",
    "faithfulness_evaluated",
    "faithfulness_evaluated_at",
)
report.update({key: previous[key] for key in GENERATION_KEYS if key in previous})

with open(out_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=2, ensure_ascii=False)
    file.write("\n")

top_k = report["top_k"]
test = report.get("split_breakdown", {}).get("test", {})
print(
    f"==> Snapshot: all Hit@{top_k}={report['hit_rate']:.0%} MRR={report['mrr_at_k']:.2f} | "
    f"test Hit@{top_k}={test.get('hit_rate', 0):.0%} MRR={test.get('mrr_at_k', 0):.2f}"
)
for row in report.get("ablation", {}).get("configs", []):
    stats = row["by_split"].get("test", {})
    latency = row["by_split"]["all"]["latency_ms"]["p50"] or 0
    print(
        f"    {row['label']:<22} test Hit@1={stats.get('hit_rates', {}).get('1', 0):.0%} "
        f"Hit@{top_k}={stats.get('hit_rate', 0):.0%} MRR={stats.get('mrr_at_k', 0):.2f} "
        f"p50={latency:.0f}ms"
    )
PY

mv reports/.metrics_snapshot.json frontend/metrics.json
rm -f reports/.previous_metrics.json
echo "==> Wrote frontend/metrics.json"
