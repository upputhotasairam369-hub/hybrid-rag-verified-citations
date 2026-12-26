from typing import Any
from pydantic import BaseModel, Field

from app.core.config import settings


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    document_ids: list[str] | None = None
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    workspace_id: str | None = None


class HybridSearchRequest(SearchRequest):
    candidate_k: int = Field(default=settings.candidate_k, ge=1, le=100)
    rrf_k: int = Field(default=settings.rrf_k, ge=1, le=1000)


class RerankSearchRequest(HybridSearchRequest):
    candidate_k: int = Field(default=settings.candidate_k, ge=1, le=100)
    rerank_k: int = Field(default=settings.rerank_k, ge=1, le=50)


class SearchResultItem(BaseModel):
    rank: int
    chunk_id: str
    content: str
    metadata: dict[str, Any]
    distance: float | None = None
    similarity_score: float | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    hybrid_rank: int | None = None
    rerank_score: float | None = None
