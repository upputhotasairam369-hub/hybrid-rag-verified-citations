from fastapi import APIRouter, HTTPException

from app.schemas.search import (
    HybridSearchRequest,
    RerankSearchRequest,
    SearchRequest,
)
from app.services.bm25_service import search_bm25
from app.services.document_service import (
    DocumentNotFoundError,
    resolve_selected_document_ids,
)
from app.services.hybrid_search import hybrid_search
from app.services.pdf_loader import PDFValidationError
from app.services.reranker_service import hybrid_search_with_reranking
from app.services.vector_store import search_embeddings


router = APIRouter(prefix="/search", tags=["Retrieval & Search"])


def _validate_query_and_scope(
    raw_query: str,
    document_ids: list[str] | None,
    workspace_id: str | None,
) -> tuple[str, str, list[str]]:
    query = raw_query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        active_workspace, selected_ids = resolve_selected_document_ids(
            document_ids=document_ids,
            workspace_id=workspace_id,
        )
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    if not selected_ids:
        raise HTTPException(
            status_code=409,
            detail="No indexed PDF documents selected or available. Upload a PDF first.",
        )
    return query, active_workspace, selected_ids


@router.post("/dense")
def dense_search(request: SearchRequest):
    query, active_workspace, selected_ids = _validate_query_and_scope(
        request.query,
        request.document_ids,
        request.workspace_id,
    )
    try:
        results = search_embeddings(
            query=query,
            top_k=request.top_k,
            document_ids=selected_ids,
            workspace_id=active_workspace,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "query": query,
        "workspace_id": active_workspace,
        "document_ids": selected_ids,
        "retrieval_type": "Dense Vector Search",
        "top_k": request.top_k,
        "total_results": len(results),
        "results": results,
    }


@router.post("/bm25")
def bm25_search(request: SearchRequest):
    query, active_workspace, selected_ids = _validate_query_and_scope(
        request.query,
        request.document_ids,
        request.workspace_id,
    )
    try:
        results = search_bm25(
            query=query,
            top_k=request.top_k,
            document_ids=selected_ids,
            workspace_id=active_workspace,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "query": query,
        "workspace_id": active_workspace,
        "document_ids": selected_ids,
        "retrieval_type": "BM25 Sparse Retrieval",
        "top_k": request.top_k,
        "total_results": len(results),
        "results": results,
    }


@router.post("/hybrid")
def hybrid_search_endpoint(request: HybridSearchRequest):
    query, active_workspace, selected_ids = _validate_query_and_scope(
        request.query,
        request.document_ids,
        request.workspace_id,
    )
    if request.candidate_k < request.top_k:
        raise HTTPException(
            status_code=400,
            detail="Candidate K must be greater than or equal to Top K.",
        )

    try:
        results = hybrid_search(
            query=query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rrf_k=request.rrf_k,
            document_ids=selected_ids,
            workspace_id=active_workspace,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        **results,
        "workspace_id": active_workspace,
        "document_ids": selected_ids,
    }


@router.post("/rerank")
def rerank_search_endpoint(request: RerankSearchRequest):
    query, active_workspace, selected_ids = _validate_query_and_scope(
        request.query,
        request.document_ids,
        request.workspace_id,
    )
    if not (request.top_k <= request.rerank_k <= request.candidate_k):
        raise HTTPException(
            status_code=400,
            detail="Expected top_k <= rerank_k <= candidate_k.",
        )

    try:
        results = hybrid_search_with_reranking(
            query=query,
            top_k=request.top_k,
            rerank_k=request.rerank_k,
            candidate_k=request.candidate_k,
            rrf_k=request.rrf_k,
            document_ids=selected_ids,
            workspace_id=active_workspace,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        **results,
        "workspace_id": active_workspace,
        "document_ids": selected_ids,
    }
