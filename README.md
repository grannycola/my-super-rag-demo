# DocsRAG Lab

[![tests](https://github.com/grannycola/my-super-rag-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/grannycola/my-super-rag-demo/actions/workflows/tests.yml)

Production-style RAG over the LangChain / LangSmith documentation: hybrid
search, cross-encoder reranking, cited answers, and an offline evaluation
dashboard. Runs on a CPU-only VPS.

**Live demo: [docsrag.am](https://docsrag.am)** · metrics dashboard:
[docsrag.am/?view=metrics](https://docsrag.am/?view=metrics)

[![DocsRAG Lab](frontend/og-image.png)](https://docsrag.am)

| Held-out test (30 q) | Hit@1 | Hit@5 | MRR@5 | Citation grounding | Faithfulness* |
|---|---:|---:|---:|---:|---:|
| Hybrid RRF + rerank | 90% | 100% | 0.94 | 100% | 73% |

\*Lexical overlap of the answer with retrieved chunks, not an LLM judge.
Full dev / test / all results and the method are in
[Retrieval Metrics Dashboard](#retrieval-metrics-dashboard).

**What is in here**

- Hybrid retrieval: bge-small vectors + BM25, fused with reciprocal rank fusion,
  then a MiniLM cross-encoder reranks top-20 → top-5
- Grounded answers with numbered citations, validated against the retrieved chunks
- 100 hand-labeled questions with evidence quotes, 70 dev / 30 held-out test
- Retrieval ablation and generation eval, published to the dashboard
- Runs in 2 Docker containers on a small CPU server: inference is serialized
  and batched, the reranker input is capped at 256 tokens (~2.4× faster),
  and public endpoints are rate-limited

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
my-super-rag-demo-1/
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
| **Held-out test** | 30 | 90% | 100% | 100% | 0.94 | 0.95 |
| Dev | 70 | 80% | 90% | 94% | 0.86 | 0.88 |
| All | 100 | 83% | 93% | 96% | 0.88 | 0.90 |

All 4 misses are dev questions. With 30 test questions, one question moves
Hit@k by about 3 points, so treat the test numbers as a range, not a benchmark.

### Ablation: what each stage adds

Same 100 questions through five retrieval configs, top-5. Latency is retrieval
only (no LLM), median per query on the 2-thread CPU server.

| Config | Test Hit@1 | Test Hit@5 | Dev Hit@1 | Dev Hit@5 | All MRR@5 | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| Vector (bge-small) | 63% | 90% | 66% | 90% | 0.75 | 64 ms |
| BM25 | 83% | 93% | 47% | 73% | 0.66 | 63 ms |
| Hybrid RRF | 70% | 93% | 74% | 87% | 0.80 | 138 ms |
| Vector + rerank | 87% | 93% | 80% | 94% | 0.87 | 4.9 s |
| **Hybrid RRF + rerank** (production) | **90%** | **100%** | **80%** | **94%** | **0.88** | 5.1 s |

What it shows:

- **The cross-encoder does most of the work.** It lifts Hit@1 from 65–73% to
  ~83% and MRR from 0.75–0.80 to 0.87–0.88: the right page moves to rank 1.
- **It is also almost all of the latency**: ~5 s of CPU per query for 20
  (question, chunk) pairs, versus ~0.1 s for retrieval itself. That is the
  first thing to optimise (fewer candidates, ONNX/quantised model, or a GPU).
- **BM25 is strong on the test split and weak on dev** (93% vs 73% Hit@5):
  the test questions happen to share more wording with the docs. Hybrid RRF
  without a reranker is no better than vector search overall (89% vs 90%
  Hit@5); fusion pays off only in combination with the reranker.
- Hybrid + rerank is the only config that finds every test source in top-5;
  over all 100 questions it beats vector + rerank by 2 points of Hit@5.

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

Tests need only the lightweight dev dependencies (models and vector stores
are mocked):

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Production deploys go through `scripts/deploy.sh` (backup, upload of the
committed HEAD, rebuild, `nginx -t` and health check, automatic rollback).

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check + index stats |
| POST | `/ingest` | Run full ingestion pipeline |
| POST | `/query` | Ask a question, get answer + citations |
| POST | `/evaluate` | Run eval pipeline, save report |

## Tech Stack

- Python, FastAPI
- Custom loaders for docs.langchain.com (llms.txt + Markdown pages)
- Chroma / Qdrant
- SentenceTransformers / OpenAI embeddings
- Groq (Llama 3.1 8B) for answer generation
- Custom retrieval and generation eval (Hit@k, MRR, nDCG, faithfulness)
- Docker, pytest

## Initial Corpus

LangChain documentation (`docs.langchain.com`).
