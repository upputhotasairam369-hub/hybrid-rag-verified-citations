from fastapi import APIRouter, Query

from app.core.config import settings
from app.services.document_service import list_documents, sanitize_workspace_id
from app.services.ollama_service import check_ollama_status
from app.services.vector_store import get_vector_store_stats


router = APIRouter(tags=["Health & Status"])


@router.get("/")
def root():
    return {
        "application": "DocuMind AI - Hybrid RAG PDF Pipeline",
        "version": "2.0.0",
        "status": "running",
    }


@router.get("/health")
def health_check(workspace_id: str | None = Query(default=None)):
    active_workspace = sanitize_workspace_id(workspace_id)
    documents = list_documents(workspace_id=active_workspace)
    return {
        "status": "healthy",
        "workspace_id": active_workspace,
        "indexed_documents": sum(
            1 for doc in documents if doc["status"] == "indexed"
        ),
        "total_documents": len(documents),
        "embedding_model": settings.embedding_model_name,
        "reranker_model": settings.reranker_model_name,
        "llm_model": settings.ollama_model,
    }


@router.get("/ollama/status")
def ollama_status():
    return check_ollama_status()


@router.get("/vector-store/status")
def vector_store_status(workspace_id: str | None = Query(default=None)):
    active_workspace = sanitize_workspace_id(workspace_id)
    return get_vector_store_stats(workspace_id=active_workspace)
