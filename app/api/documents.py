from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentPageResponse,
    DocumentRecord,
    DocumentReindexResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from app.services.document_service import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    delete_document,
    get_document,
    get_document_file_path,
    get_document_page,
    list_documents,
    reindex_document,
    sanitize_workspace_id,
    upload_and_index_pdf,
)
from app.services.pdf_loader import PDFOCRRequiredError, PDFValidationError
from app.services.vector_store import get_chunks_from_store


router = APIRouter(tags=["Documents"])


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_pdf(
    file: UploadFile = File(...),
    workspace_id: str | None = Form(default=None),
):
    file_bytes = await file.read()
    try:
        record = upload_and_index_pdf(
            file_bytes=file_bytes,
            filename=file.filename,
            workspace_id=workspace_id,
        )
    except DuplicateDocumentError as error:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": str(error),
                "existing_document_id": error.existing_document_id,
                "existing_filename": error.existing_filename,
            },
        )
    except PDFOCRRequiredError as error:
        return JSONResponse(
            status_code=422,
            content={
                "detail": str(error),
                "status": "ocr_required",
                "ocr_required": True,
                "page_count": error.page_count,
            },
        )
    except PDFValidationError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return {
        "message": "PDF uploaded and indexed successfully.",
        "document": record,
    }


@router.get("/documents", response_model=DocumentListResponse)
def get_documents(workspace_id: str | None = Query(default=None)):
    active_workspace = sanitize_workspace_id(workspace_id)
    documents = list_documents(workspace_id=active_workspace)
    return {
        "workspace_id": active_workspace,
        "total_documents": len(documents),
        "documents": documents,
    }


@router.get("/documents/{document_id}", response_model=DocumentRecord)
def get_document_details(
    document_id: str,
    workspace_id: str | None = Query(default=None),
):
    try:
        return get_document(document_id=document_id, workspace_id=workspace_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.get("/documents/{document_id}/status", response_model=DocumentStatusResponse)
def get_document_status(
    document_id: str,
    workspace_id: str | None = Query(default=None),
):
    try:
        record = get_document(document_id=document_id, workspace_id=workspace_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    return {
        "document_id": record["document_id"],
        "workspace_id": record["workspace_id"],
        "filename": record["filename"],
        "status": record["status"],
        "ocr_required": record["ocr_required"],
        "page_count": record["page_count"],
        "extractable_pages": record["extractable_pages"],
        "chunk_count": record["chunk_count"],
        "error_message": record["error_message"],
        "updated_at": record["updated_at"],
    }


@router.get("/documents/{document_id}/file")
def download_document_file(
    document_id: str,
    workspace_id: str | None = Query(default=None),
):
    try:
        record, file_path = get_document_file_path(
            document_id=document_id,
            workspace_id=workspace_id,
        )
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        filename=record["filename"],
        content_disposition_type="inline",
    )


@router.get(
    "/documents/{document_id}/pages/{page_number}",
    response_model=DocumentPageResponse,
)
def read_document_page(
    document_id: str,
    page_number: int,
    workspace_id: str | None = Query(default=None),
):
    try:
        return get_document_page(
            document_id=document_id,
            page_number=page_number,
            workspace_id=workspace_id,
        )
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.get("/documents/{document_id}/pages/{page_number}/preview")
def preview_document_page(
    document_id: str,
    page_number: int,
    workspace_id: str | None = Query(default=None),
):
    import pymupdf

    try:
        _, file_path = get_document_file_path(
            document_id=document_id,
            workspace_id=workspace_id,
        )
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be at least 1.")

    doc = pymupdf.open(str(file_path))
    try:
        if page_number > doc.page_count:
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} does not exist (total pages: {doc.page_count}).",
            )
        page = doc.load_page(page_number - 1)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
        png_bytes = pixmap.tobytes("png")
    finally:
        doc.close()

    return Response(content=png_bytes, media_type="image/png")


@router.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
def remove_document(
    document_id: str,
    workspace_id: str | None = Query(default=None),
):
    try:
        return delete_document(document_id=document_id, workspace_id=workspace_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.post("/documents/{document_id}/reindex", response_model=DocumentReindexResponse)
def reindex_uploaded_document(
    document_id: str,
    workspace_id: str | None = Query(default=None),
):
    try:
        return reindex_document(document_id=document_id, workspace_id=workspace_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PDFOCRRequiredError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except PDFValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.get("/chunks")
def get_chunks(
    document_id: str | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
):
    active_workspace = sanitize_workspace_id(workspace_id)
    doc_ids = [document_id] if document_id else None
    chunks = get_chunks_from_store(
        workspace_id=active_workspace,
        document_ids=doc_ids,
    )
    return {
        "workspace_id": active_workspace,
        "total_chunks": len(chunks),
        "chunks": chunks,
    }


@router.get("/embeddings")
def get_embeddings_summary(
    document_id: str | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
):
    from app.services.embedding_service import get_embedding_model

    active_workspace = sanitize_workspace_id(workspace_id)
    doc_ids = [document_id] if document_id else None
    chunks = get_chunks_from_store(
        workspace_id=active_workspace,
        document_ids=doc_ids,
    )
    model = get_embedding_model()
    return {
        "workspace_id": active_workspace,
        "embedding_model": str(model),
        "embedding_dimension": model.get_sentence_embedding_dimension(),
        "total_indexed_chunks": len(chunks),
    }
