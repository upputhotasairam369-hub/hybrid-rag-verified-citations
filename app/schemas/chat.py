from typing import Literal
from pydantic import BaseModel, Field

from app.core.config import settings


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_ids: list[str] | None = None
    top_k: int = Field(default=settings.top_k, ge=1, le=5)
    rerank_k: int = Field(default=settings.rerank_k, ge=1, le=50)
    candidate_k: int = Field(default=settings.candidate_k, ge=1, le=100)
    rrf_k: int = Field(default=settings.rrf_k, ge=1, le=1000)
    answer_mode: Literal["generated", "verified"] = "verified"
    workspace_id: str | None = None


class CitationItem(BaseModel):
    source_id: str
    document_id: str
    chunk_id: str
    source: str
    page_number: int
    quote: str
    verified: bool
    start_index: int | None = None
    end_index: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class AskResponse(BaseModel):
    question: str
    answer: str | None
    model: str
    answer_mode: str
    status: str
    source_verification: str
    claim_verification: str
    citations: list[CitationItem]
    retrieved_chunks: int = 0
    reason: str | None = None
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    total_latency_ms: float | None = None
