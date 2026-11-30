# DocsRAG Lab

[![tests](https://github.com/grannycola/my-super-rag-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/grannycola/my-super-rag-demo/actions/workflows/tests.yml)

A RAG system over the LangChain / LangSmith documentation: hybrid search,
a cross-encoder reranker, answers with citations, and an evaluation dashboard.
It runs on a single 2 GB CPU server.

Live demo: [docsrag.am](https://docsrag.am). Metrics: [docsrag.am/?view=metrics](https://docsrag.am/?view=metrics).

[![DocsRAG Lab](frontend/og-image.png)](https://docsrag.am)

Retrieval on the 30 held-out test questions:

| Hit@1 | Hit@5 | MRR@5 |
|---:|---:|---:|
| 90% | 100% | 0.94 |

## How it works

```
question -> BM25 + vector search (top-20 each) -> reciprocal rank fusion
         -> cross-encoder rerank to top-5 -> Llama 3.1 8B (Groq) -> answer with [n] citations
```

- Ingestion reads the page list from `docs.langchain.com/llms.txt`, downloads the
  Markdown pages and splits them by section, keeping code blocks intact
  (10,437 chunks). Each chunk keeps its source URL, title and heading path.
- Embeddings: `bge-small-en-v1.5`, stored in Chroma. BM25 runs in memory.
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, input capped at 256 tokens.
- The LLM must cite chunks as `[n]`; citations are mapped back to source pages,
  and the answer is marked as a refusal when the context does not cover the question.
- `src/embeddings/` and `src/vectorstore/` also have adapters for other embedding
  models and Qdrant. They are not used in production and not evaluated.

The UI is plain HTML/JS served by nginx. Next to the chat it shows the
retrieved chunks with their scores, so you can see why an answer was given.

## Evaluation

`data/eval_questions.jsonl` has 100 questions written from the docs, each with
the source page, an exact evidence quote and a reference answer. 70 are used
for development and 30 are held out as a test set.

| Split | Questions | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| Test | 30 | 90% | 100% | 100% | 0.94 | 0.95 |
| Dev | 70 | 80% | 90% | 94% | 0.86 | 0.88 |
| All | 100 | 83% | 93% | 96% | 0.88 | 0.90 |

The 4 misses are all dev questions. With 30 test questions a single question
moves Hit@k by about 3 points, so read the test numbers as a rough range.

Ablation over the same questions (latency is retrieval only, median per query):

| Config | Test Hit@1 | Test Hit@5 | Dev Hit@1 | Dev Hit@5 | All MRR@5 | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Vector | 63% | 90% | 66% | 90% | 0.75 | 64 ms |
| BM25 | 83% | 93% | 47% | 73% | 0.66 | 63 ms |
| Hybrid (RRF) | 70% | 93% | 74% | 87% | 0.80 | 138 ms |
| Vector + rerank | 87% | 93% | 80% | 94% | 0.87 | 4.9 s |
| Hybrid + rerank (used) | 90% | 100% | 80% | 94% | 0.88 | 5.1 s |

- The reranker gives most of the gain: Hit@1 goes from 65-73% to about 83%.
- It also costs almost all of the latency, about 5 s per query on this CPU.
  That is the next thing to fix.
- Hybrid search alone is not better than vector search (89% vs 90% Hit@5 over
  all questions). It only helps together with the reranker.
- BM25 does much better on the test split than on dev, because those test
  questions reuse more of the docs' wording.

Answer quality on the test split: every citation points to a retrieved chunk,
77% of answers contain all expected keywords, and 73% of answer words appear in
the retrieved context (a lexical check, not an LLM judge).

## Running it

```bash
cp .env.example .env            # add GROQ_API_KEY
pip install -r requirements.txt
uvicorn src.api.app:app --reload
# or: docker compose up
```

Tests mock the models and vector store, so they only need the dev dependencies:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Evaluation:

```bash
python -m src.evaluate_retrieval --mode hybrid --rerank --top-k 5 --split test
python -m src.evaluate_retrieval --ablation --top-k 5   # all five configs
python -m src.evaluate_generation --split test          # calls the LLM
./scripts/update_metrics.sh 5                           # refresh the dashboard snapshot
```

`scripts/deploy.sh` deploys to the server: backup, upload of the committed
code, rebuild, nginx config and health checks, and rollback if a check fails.

## API

| Method | Path | |
|---|---|---|
| GET | `/health` | status and index size |
| POST | `/retrieve` | top chunks for a question |
| POST | `/generate` | answer from given chunks |
| POST | `/query` | retrieve + generate in one call |
| POST | `/ingest` | (re)index pages, needs `X-Admin-Key` |
| POST | `/evaluate` | run the eval, needs `X-Admin-Key` |

Public endpoints are rate-limited in nginx and size-limited in the API.

## Stack

Python, FastAPI, sentence-transformers, Chroma, rank-bm25, Groq, nginx,
Docker Compose, pytest, GitHub Actions.
