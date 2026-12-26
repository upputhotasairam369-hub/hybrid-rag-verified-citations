from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    document_id: str
    workspace_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    extractable_pages: int
    chunk_count: int
    status: str
    ocr_required: bool = False
    error_message: str | None = None
    uploaded_at: str
    updated_at: str


class DocumentUploadResponse(BaseModel):
    message: str
    document: DocumentRecord


class DocumentListResponse(BaseModel):
    workspace_id: str
    total_documents: int
    documents: list[DocumentRecord]


class DocumentStatusResponse(BaseModel):
    document_id: str
    workspace_id: str
    filename: str
    status: str
    ocr_required: bool = False
    page_count: int
    extractable_pages: int
    chunk_count: int
    error_message: str | None = None
    updated_at: str


class DocumentPageResponse(BaseModel):
    document_id: str
    workspace_id: str
    filename: str
    page_number: int
    total_pages: int
    content: str


class DocumentDeleteResponse(BaseModel):
    message: str
    document_id: str
    workspace_id: str
    removed_chunks: int


class DocumentReindexResponse(BaseModel):
    message: str
    document: DocumentRecord
    removed_stale_chunks: int


class ChunkInspectQuery(BaseModel):
    document_ids: list[str] | None = None
    chunk_size: int = Field(default=500, ge=50, le=5000)
    chunk_overlap: int = Field(default=100, ge=0)
