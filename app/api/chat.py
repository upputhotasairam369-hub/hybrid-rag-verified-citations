import time

import httpx
from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.schemas.chat import AskRequest, AskResponse
from app.services.citation_service import (
    verify_citations,
    verify_generated_citations,
)
from app.services.context_builder import build_context
from app.services.document_service import (
    DocumentNotFoundError,
    resolve_selected_document_ids,
)
from app.services.ollama_service import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    generate_answer,
    select_evidence,
)
from app.services.pdf_loader import PDFValidationError
from app.services.reranker_service import hybrid_search_with_reranking


router = APIRouter(tags=["Question Answering"])


def _run_question_answering(
    request: AskRequest,
    forced_mode: str | None = None,
) -> dict:
    total_start = time.perf_counter()
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if not (1 <= request.top_k <= request.rerank_k <= request.candidate_k):
        raise HTTPException(
            status_code=400,
            detail="Expected 1 <= top_k <= rerank_k <= candidate_k.",
        )

    try:
        active_workspace, selected_ids = resolve_selected_document_ids(
            document_ids=request.document_ids,
            workspace_id=request.workspace_id,
        )
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    if not selected_ids:
        raise HTTPException(
            status_code=409,
            detail="No indexed PDF documents available. Upload and select at least one PDF.",
        )

    retrieval_start = time.perf_counter()
    try:
        retrieval_results = hybrid_search_with_reranking(
            query=question,
            top_k=request.top_k,
            rerank_k=request.rerank_k,
            candidate_k=request.candidate_k,
            rrf_k=request.rrf_k,
            document_ids=selected_ids,
            workspace_id=active_workspace,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    retrieval_latency_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)

    context = build_context(retrieval_results["results"])
    mode = forced_mode or request.answer_mode

    if not context:
        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "model": settings.ollama_model,
            "answer_mode": mode,
            "status": "insufficient_evidence",
            "source_verification": "not_applicable",
            "claim_verification": "not_applicable",
            "citations": [],
            "retrieved_chunks": 0,
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": 0.0,
            "total_latency_ms": total_latency_ms,
        }

    gen_start = time.perf_counter()
    try:
        if mode == "generated":
            llm_output = generate_answer(query=question, context=context)
        else:
            llm_output = select_evidence(query=question, context=context)
    except httpx.TimeoutException as error:
        raise HTTPException(
            status_code=504,
            detail="Ollama response timed out.",
        ) from error
    except httpx.ConnectError as error:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama service.",
        ) from error
    except httpx.HTTPStatusError as error:
        status_code = error.response.status_code if error.response is not None else 502
        if status_code == 404:
            raise HTTPException(
                status_code=503,
                detail=f"Ollama model '{settings.ollama_model}' is unavailable.",
            ) from error
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an HTTP error.",
        ) from error
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned an invalid structured response: {error}",
        ) from error
    generation_latency_ms = round((time.perf_counter() - gen_start) * 1000, 2)

    if mode == "generated":
        verification = verify_generated_citations(
            context=context,
            generated=llm_output,
            workspace_id=active_workspace,
        )
    else:
        verification = verify_citations(
            context=context,
            selection=llm_output,
            workspace_id=active_workspace,
        )

    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

    return {
        "question": question,
        "answer": verification["answer"],
        "model": settings.ollama_model,
        "answer_mode": mode,
        "status": verification["status"],
        "source_verification": verification["source_verification"],
        "claim_verification": verification["claim_verification"],
        "citations": verification["citations"],
        "retrieved_chunks": len(context),
        "reason": verification.get("reason"),
        "retrieval_latency_ms": retrieval_latency_ms,
        "generation_latency_ms": generation_latency_ms,
        "total_latency_ms": total_latency_ms,
    }


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    return _run_question_answering(request=request)


@router.post("/ask/verified", response_model=AskResponse)
def ask_verified_question(request: AskRequest):
    return _run_question_answering(request=request, forced_mode="verified")
