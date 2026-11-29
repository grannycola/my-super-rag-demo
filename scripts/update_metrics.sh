#!/usr/bin/env bash
# Generate retrieval eval report and copy to frontend/metrics.json
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TOP_K="${1:-5}"

echo "==> Running hybrid retrieval eval with reranking (top_k=${TOP_K})..."

if docker compose ps api --status running -q 2>/dev/null | grep -q .; then
  USE_DOCKER=true
  docker compose exec -T api python -m src.evaluate_retrieval \
    --mode hybrid \
    --rerank \
    --top-k "$TOP_K"
else
  USE_DOCKER=false
  python -m src.evaluate_retrieval \
    --mode hybrid \
    --rerank \
    --top-k "$TOP_K"
fi

cp reports/retrieval_eval.json frontend/metrics.json
if [[ "$USE_DOCKER" == true ]]; then
  REPORT_READER=(docker compose exec -T api python)
  REPORT_PATH="/app/reports/retrieval_eval.json"
else
  REPORT_READER=(python)
  REPORT_PATH="frontend/metrics.json"
fi

"${REPORT_READER[@]}" - "$REPORT_PATH" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    report = json.load(file)

print(
    "==> Wrote frontend/metrics.json "
    f"(Hit@{report['top_k']}={report['hit_rate']:.0%}, "
    f"MRR={report['mrr_at_k']:.2f}, "
    f"nDCG={report['ndcg_at_k']:.2f}, "
    f"diversity={report['source_diversity_at_k']:.0%})"
)
PY
