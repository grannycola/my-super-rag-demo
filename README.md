# DocsRAG Lab

Production-style RAG system for technical documentation.

## Architecture

```
docs source
   ↓
crawler / loader
   ↓
document parser
   ↓
cleaner / normalizer
   ↓
chunker
   ↓
metadata enricher
   ↓
embedding model
   ↓
vector database
   ↓
retriever
   ↓
reranker
   ↓
context builder
   ↓
prompt builder
   ↓
LLM
   ↓
answer + citations
   ↓
evaluation pipeline
```

## Project Structure

```
docsrags-lab/
├── data/
│   ├── raw/
│   ├── processed/
│   └── eval_questions.jsonl
├── src/
│   ├── loaders/
│   ├── preprocessing/
│   ├── chunking/
│   ├── embeddings/
│   ├── vectorstore/
│   ├── retrieval/
│   ├── reranking/
│   ├── generation/
│   ├── evaluation/
│   ├── api/
│   ├── ingest.py
│   ├── chunk.py
│   ├── embed.py
│   ├── retrieve.py
│   ├── rerank.py
│   ├── generate.py
│   └── evaluate.py
├── tests/
├── reports/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Components

| # | Component | Module |
|---|-----------|--------|
| 1 | Ingestion | `src/loaders/` |
| 2 | Preprocessing | `src/preprocessing/` |
| 3 | Chunking | `src/chunking/` |
| 4 | Metadata | `chunk_id`, `source_url`, `title`, `section`, `heading_path` |
| 5 | Embeddings | `src/embeddings/` — bge-small, bge-base, e5-base, OpenAI |
| 6 | Storage | `src/vectorstore/` — Chroma, Qdrant |
| 7 | Retrieval | `src/retrieval/` — vector, BM25, hybrid |
| 8 | Reranking | `src/reranking/` — cross-encoder |
| 9 | Generation | `src/generation/` — context + prompt + LLM |
| 10 | Evaluation | `src/evaluation/` — metrics + report |

## Query Flow

```
user question → query normalization → embedding → top-20 retrieval
→ rerank to top-5 → context assembly → LLM answer → citations validation → response
```

## Eval Flow

```
eval_questions.jsonl → retrieval → check expected_source_url in top-k
→ generation → check expected_keywords → save report to reports/
```

## Retrieval Metrics Dashboard

Open the **Metrics** tab in the frontend (or `/?view=metrics`) to inspect the
latest offline retrieval snapshot. The dashboard reports:

- Hit@1, Hit@3, and Hit@5
- MRR@k and nDCG@k
- source diversity and duplicate rate
- performance by question difficulty
- expected-source rank for every evaluation question

- an ablation table: what vector search, BM25, hybrid RRF and reranking each add

The default labeled set is `data/eval_questions.jsonl`: 100 source-grounded
questions with reference answers and exact evidence quotes, split **70 dev /
30 held-out test**. The dashboard opens on the held-out test slice and can
switch to dev or all; the same split metrics are in every report.

### Results (hybrid RRF + cross-encoder rerank, top-5)

| Split | Queries | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out test** | 30 | 93% | 100% | 100% | 0.96 | 0.97 |
| Dev | 70 | 79% | 90% | 94% | 0.85 | 0.87 |
| All | 100 | 83% | 93% | 96% | 0.88 | 0.90 |

All 4 misses are dev questions. With 30 test questions, one question moves
Hit@k by about 3 points, so treat the test numbers as a range, not a benchmark.

### Refreshing the snapshot

```bash
./scripts/update_metrics.sh 5
```

This runs the **ablation**: the same questions through five retrieval configs
(vector, BM25, hybrid RRF, vector + rerank, hybrid RRF + rerank), with p50/p95
retrieval latency per config. It writes:

- `reports/retrieval_eval.json` / `.md` — production config (hybrid + rerank), per question
- `reports/retrieval_ablation.json` / `.md` — the ablation table
- `frontend/metrics.json` — dashboard snapshot; generation metrics
  (faithfulness, keyword pass rate) from the previous snapshot are kept

Single runs are also available:

```bash
python -m src.evaluate_retrieval --mode hybrid --rerank --top-k 5 --split test
python -m src.evaluate_retrieval --ablation --top-k 5
python -m src.evaluate_generation --split test   # answer faithfulness, slower (calls the LLM)
```

Answer-generation quality is evaluated separately from retrieval.

## Quick Start

```bash
cp .env.example .env
pip install -r requirements.txt

# Start API
uvicorn src.api.app:app --reload

# Or with Docker + Qdrant
docker compose up
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check + index stats |
| POST | `/ingest` | Run full ingestion pipeline |
| POST | `/query` | Ask a question, get answer + citations |
| POST | `/evaluate` | Run eval pipeline, save report |

## Tech Stack

- Python, FastAPI
- LangChain (loaders)
- Chroma / Qdrant
- SentenceTransformers / OpenAI embeddings
- Custom eval + RAGAS (planned)
- Docker, pytest

## Initial Corpus

LangChain documentation (`docs.langchain.com`).
