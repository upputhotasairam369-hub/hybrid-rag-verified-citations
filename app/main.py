from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.search import router as search_router
from app.core.config import ensure_storage_directories
from app.services.document_service import init_document_registry


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_storage_directories()
    init_document_registry()
    yield


app = FastAPI(
    title="DocuMind AI - Hybrid RAG PDF Pipeline",
    description=(
        "End-to-End Hybrid Search (Dense + BM25 + RRF + Cross-Encoder) "
        "with Local Qwen/Ollama Generation and Verified PDF Page Citations"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)
