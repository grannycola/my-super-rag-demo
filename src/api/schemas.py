"""Pydantic schemas for API requests and responses."""

from typing import Annotated

from pydantic import BaseModel, Field, field_validator

# Public demo limits: keep requests small so the CPU server and the LLM key
# cannot be used for arbitrary long prompts.
MAX_QUESTION_CHARS = 1000
MAX_TOP_K = 50
MAX_CHUNKS = 10
MAX_CHUNK_CHARS = 8000

Question = Annotated[str, Field(min_length=1, max_length=MAX_QUESTION_CHARS)]
TopK = Annotated[int | None, Field(ge=1, le=MAX_TOP_K)]


class IngestRequest(BaseModel):
    source: str = Field(default="langchain", description="langchain | urls")
    urls: list[str] | None = None


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_indexed: int
    message: str


class QueryRequest(BaseModel):
    question: Question
    top_k: TopK = None
    rerank: bool = True


class Citation(BaseModel):
    citation_id: str
    source_url: str
    title: str
    section: str
    chunk_id: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    chunks_used: int


class RetrieveRequest(BaseModel):
    question: Question
    top_k: TopK = None
    rerank: bool = True


class RetrievedChunk(BaseModel):
    rank: int
    chunk_id: str
    title: str
    source_url: str
    section: str
    score: float | None = None
    rerank_score: float | None = None
    snippet: str
    text: str


class RetrieveResponse(BaseModel):
    question: str
    chunks: list[RetrievedChunk]
    total: int


class GenerateChunk(RetrievedChunk):
    """Chunk sent back by the client for generation; text is capped, not rejected."""

    @field_validator("text")
    @classmethod
    def cap_text(cls, text: str) -> str:
        return text[:MAX_CHUNK_CHARS]


class GenerateRequest(BaseModel):
    question: Question
    chunks: Annotated[list[GenerateChunk], Field(max_length=MAX_CHUNKS)]


class GenerateResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    chunks_used: int


class EvaluateResponse(BaseModel):
    total_questions: int
    retrieval_recall: float | None
    keyword_pass_rate: float | None
    report_path: str | None


class HealthResponse(BaseModel):
    status: str
    vector_store: str
    indexed_chunks: int
    retrieval_hit_rate: float | None = None
