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

The default labeled set is `data/eval_questions.jsonl`: 100 source-grounded
questions with reference answers and exact evidence quotes, split **70 dev /
30 held-out test**. Use `--split test` to score only the hidden slice.

Refresh the snapshot after retrieval changes:

```bash
./scripts/update_metrics.sh 5
```

Each run writes both `reports/retrieval_eval.json` for machine consumption and
`reports/retrieval_eval.md` for a human-readable evaluation report. The JSON
snapshot is also copied to `frontend/metrics.json`.

The default dashboard snapshot mirrors the production retrieval path: hybrid
search produces the candidate set and the cross-encoder reranks it to top-5.
Answer-generation quality is intentionally evaluated separately.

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
