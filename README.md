# DocuMind AI — Hybrid RAG Pipeline with PDF Question Answering and Verified Citations

An end-to-end, privacy-first **Hybrid Retrieval-Augmented Generation (RAG)** application for **PDF Question Answering** featuring **Dense Semantic Search + BM25 Sparse Retrieval + Reciprocal Rank Fusion (RRF) + Cross-Encoder Reranking**, local **Ollama (`qwen2.5:3b`)** inference, and **independent PDF page-level citation verification** exposed through a **FastAPI** backend and **Streamlit** frontend.

---

## 1. Project Overview & Problem Statement

Standard RAG pipelines often suffer from three weaknesses:
1. **Single-retriever blind spots**: Dense embeddings miss exact technical keywords/codes, while keyword search misses semantic paraphrases.
2. **Unverified citations and hallucinations**: LLMs can invent source references, cite wrong page numbers, or fabricate quotes without verifying against original documents.
3. **Static local text assumptions**: Many prototypes rely on hardcoded `.txt` files instead of letting users upload, manage, scope, and inspect real PDFs.

**DocuMind AI** solves these issues by letting users upload their own PDFs via a clean web interface, starting from an empty knowledge base, retrieving evidence through a multi-stage hybrid pipeline, and verifying every cited quotation directly against the original stored PDF file and page on disk.

---

## 2. Key Features

- **Dynamic PDF Upload & Indexing**: Drag-and-drop PDF ingestion via PyMuPDF (`pymupdf`) with file-extension checks, PDF magic-header checks, corruption/encryption rejection, scanned-PDF detection (`ocr_required`), SHA-256 duplicate prevention per workspace, and automatic page-wise indexing.
- **Persistent Document & Workspace Management**: SQLite metadata registry (`documents.db`) + persistent ChromaDB storage (`storage/chroma_db/`) + on-disk PDF retention (`storage/uploads/`) supporting listing, status inspection, original PDF viewing/page PNG preview, reindexing, deletion, and workspace isolation.
- **Page-Aware Recursive Chunking**: `RecursiveCharacterTextSplitter` processes each PDF page individually (`page_number >= 1`), verifies exact character offsets (`start_index`, `end_index`), sub-splits chunks exceeding the embedding model's token limit (preventing silent truncation), and generates deterministic SHA-256 chunk IDs.
- **Hybrid Retrieval Pipeline**:
  - Dense retrieval: `sentence-transformers/all-MiniLM-L6-v2` (384-d cosine similarity in ChromaDB)
  - Sparse retrieval: `BM25Plus` (`rank-bm25`) with technical hyphen-preserving tokenization and automatic cache invalidation
  - Fusion: Reciprocal Rank Fusion (`rrf_k = 60`, `candidate_k = 20`)
  - Reranking: Cross-Encoder `cross-encoder/ms-marco-MiniLM-L6-v2` (`rerank_k = 10` -> `top_k = 3`)
  - All stages strictly filter to user-selected `document_ids` within the active `workspace_id`.
- **Two Distinct Verification Modes**:
  - **Strict Verified Mode (`POST /ask/verified`)**: Qwen selects evidence `source_ids`; Python independently verifies file existence, workspace authorization, file SHA-256 checksum, page bounds, character offsets, exact page text match, and chunk hash before returning verbatim verified quotes.
  - **Generated Answer Mode (`POST /ask`)**: Qwen synthesizes a concise grounded answer and cites `source_ids`. Python verifies every cited source against the original PDF and explicitly labels `source_verification: "verified"` separately from `claim_verification: "unverified_generated_summary"`.
- **Prompt-Injection & Abstention Safeguards**: Document text is treated as untrusted data; insufficient evidence returns `"I could not find sufficient information in the selected documents to answer this question."`.
- **Docker Compose Deployment**: Multi-container orchestration (`frontend`, `backend`, `ollama`, `ollama-init`) with persistent named volumes and private internal Ollama networking.

---

## 3. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Streamlit, HTTPX |
| **Backend API** | Python 3.12 / 3.14, FastAPI, Uvicorn, Pydantic v2 |
| **PDF Parsing** | PyMuPDF (`pymupdf`), `python-multipart` |
| **Chunking** | LangChain `RecursiveCharacterTextSplitter` |
| **Dense Retrieval** | `sentence-transformers/all-MiniLM-L6-v2` (384-d), ChromaDB `PersistentClient` |
| **Sparse Retrieval** | `rank-bm25` (`BM25Plus`) |
| **Reranking** | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| **Local LLM** | Ollama + `qwen2.5:3b` (temperature `0`, structured JSON schema) |
| **Metadata Registry** | SQLite |
| **Deployment & CI** | Docker, Docker Compose, GitHub Actions (`pytest`) |

---

## 4. System Architecture

```mermaid
flowchart TD
    User["User Browser"] -->|"HTTP :8501"| UI["Streamlit Frontend"]
    UI -->|"HTTP REST API"| API["FastAPI Backend (:8000)"]

    subgraph Backend["FastAPI Services"]
        API --> DocSvc["Document Service (SQLite)"]
        API --> PDFLoader["PyMuPDF Extractor"]
        API --> Chunker["Page-Aware Chunker"]
        API --> Retrieval["Hybrid Search + Reranker"]
        API --> Verifier["PDF Citation Verifier"]
        API --> LLM["Ollama HTTPX Client"]
    end

    DocSvc --> SQLite[("SQLite (documents.db)")]
    DocSvc --> Uploads[("storage/uploads")]
    Retrieval --> Chroma[("ChromaDB PersistentClient")]
    Retrieval --> BM25["BM25Plus Cache"]
    LLM -->|"Internal :11434"| Ollama["Ollama (qwen2.5:3b)"]
    Verifier -->|"Verify File Hash & Page"| Uploads
```

Additional detailed Mermaid diagrams for ingestion, hybrid retrieval, citation verification, and Docker deployment are documented in [docs/architecture.md](docs/architecture.md).

---

## 5. Retrieval & Verification Methodology

### PDF Ingestion Pipeline

```mermaid
flowchart TD
    Upload["POST /documents/upload"] --> Validate["Validate .pdf, size, header, encryption"]
    Validate --> Hash["SHA-256 Checksum + Duplicate Check"]
    Hash --> Extract["Page-by-Page Text Extraction (PyMuPDF)"]
    Extract --> Scanned{"Extractable Text Found?"}
    Scanned -->|"No"| OCR["422 Error: ocr_required=true"]
    Scanned -->|"Yes"| Chunk["Page-Aware Recursive Chunking + Token Limit Split"]
    Chunk --> Embed["384-d Embeddings -> ChromaDB Upsert"]
    Embed --> Cache["Register SQLite + Invalidate BM25 Cache"]
```

### Hybrid Retrieval Pipeline

```mermaid
flowchart TD
    Q["Question + Selected document_ids"] --> D["Dense Search (ChromaDB Cosine, k=20)"]
    Q --> S["BM25Plus Search (Tokenized, k=20)"]
    D --> RRF["Reciprocal Rank Fusion (k=60, Deduplicated)"]
    S --> RRF
    RRF --> CE["Cross-Encoder Reranker (top 10 -> top 3)"]
    CE --> Ctx["Context Builder (S1, S2, S3)"]
```

1. **Dense Retrieval**: Encodes the query and chunks into L2-normalized 384-dimensional vectors with `all-MiniLM-L6-v2` and queries ChromaDB with cosine distance filtered by `workspace_id` and `document_id`.
2. **BM25 Sparse Retrieval**: Uses `BM25Plus` (`k1=1.5`, `b=0.75`, `delta=0`) with regex tokenization `r"\w+(?:-\w+)*"` to preserve technical identifiers (e.g., `VPN-GW01`). The cached index invalidates automatically on upload, reindex, or deletion.
3. **Reciprocal Rank Fusion (RRF)**: Combines dense and BM25 rankings cleanly without score normalization scale bias:

   $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

4. **Cross-Encoder Reranking**: `cross-encoder/ms-marco-MiniLM-L6-v2` jointly scores `(question, passage)` pairs for the top 10 RRF candidates and selects the top 3 passages (`MAX_PAIR_TOKENS = 512`).
5. **Ollama & Qwen Integration**: Sends labeled evidence (`S1`, `S2`, `S3`) at `temperature = 0` with Pydantic JSON schema enforcement (`format`), guarding against connection errors (`503`), model unavailability (`503`), timeouts (`504`), and prompt injection inside PDFs.
6. **PDF Page-Level Citation Verification**: Independently validates 10 conditions against disk storage: source ID existence, document authorization in workspace, file existence, live file SHA-256 checksum, 1-indexed page bounds, valid `start_index`/`end_index` offsets, exact substring match on the extracted PDF page, SHA-256 `chunk_id` recalculation, quote matching, and rejection of fabricated IDs.

```mermaid
flowchart TD
    LLM["Qwen Structured JSON Output"] --> Suff{"sufficient_evidence?"}
    Suff -->|"False"| Abstain["Return Insufficient Information"]
    Suff -->|"True"| Check["Check source_id, workspace, PDF file, SHA-256, page, offsets, quote, chunk_id"]
    Check -->|"Fail"| Reject["Reject: verification_failed"]
    Check -->|"Pass"| Verified["Return Verified Page-Level Citations"]
```

---

## 6. Project Folder Structure

```text
LLMs/
|-- app/
|   |-- __init__.py
|   |-- main.py                      # FastAPI app & lifespan initialization
|   |-- api/
|   |   |-- __init__.py
|   |   |-- chat.py                  # /ask, /ask/verified
|   |   |-- documents.py             # /documents/*, /chunks, /embeddings
|   |   |-- health.py                # /, /health, /ollama/status, /vector-store/status
|   |   |-- search.py                # /search/dense, /bm25, /hybrid, /rerank
|   |-- core/
|   |   |-- __init__.py
|   |   |-- config.py                # Environment-based Settings
|   |-- schemas/
|   |   |-- __init__.py
|   |   |-- chat.py
|   |   |-- documents.py
|   |   |-- search.py
|   |-- services/
|       |-- __init__.py
|       |-- bm25_service.py          # BM25Plus + cache invalidation
|       |-- citation_service.py      # 10-point PDF citation verifier
|       |-- context_builder.py       # S1/S2/S3 evidence formatting
|       |-- document_service.py      # SQLite registry & lifecycle orchestration
|       |-- embedding_service.py     # SentenceTransformer model & encoding
|       |-- hybrid_search.py         # RRF fusion
|       |-- ollama_service.py        # Qwen structured JSON & status checks
|       |-- pdf_loader.py            # PyMuPDF extraction & validation
|       |-- reranker_service.py      # Cross-Encoder reranking
|       |-- text_chunker.py          # Page-aware recursive splitter + token guard
|       |-- vector_store.py          # ChromaDB PersistentClient scoped filtering
|-- frontend/
|   |-- .streamlit/config.toml
|   |-- components/
|   |   |-- __init__.py
|   |   |-- citations.py             # Citation cards, scores, PDF page previews
|   |   |-- sidebar.py               # Uploader, document manager, settings
|   |-- api_client.py                # HTTP REST client to FastAPI
|   |-- Dockerfile
|   |-- requirements.txt
|   |-- streamlit_app.py             # DocuMind AI Streamlit UI
|-- deploy/
|   |-- huggingface/
|       |-- Dockerfile
|       |-- entrypoint.sh
|-- docs/
|   |-- architecture.md
|   |-- huggingface_spaces.md
|   |-- screenshots/                 # Place captured UI screenshots here
|-- tests/
|   |-- conftest.py
|   |-- test_api.py
|   |-- test_chunking.py
|   |-- test_citations.py
|   |-- test_pdf_loader.py
|   |-- test_reranker.py
|   |-- test_retrieval.py
|   |-- test_rrf.py
|-- .github/workflows/tests.yml
|-- .dockerignore
|-- .env.example
|-- .gitignore
|-- compose.yaml
|-- compose.gpu.yaml
|-- Dockerfile
|-- pyproject.toml
|-- requirements.txt
|-- README.md
```

---

## 7. Prerequisites & Local Installation

### Prerequisites
- Python 3.11+ (tested locally with Python 3.14)
- [Ollama](https://ollama.com/) installed locally (for local non-Docker runs) with `qwen2.5:3b` pulled:
  ```bash
  ollama pull qwen2.5:3b
  ```
- Optional: Docker & Docker Compose (for containerized deployment)

### Local Installation (Windows / Linux / macOS)

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install backend and frontend dependencies:
   ```bash
   pip install -r requirements.txt
   pip install -r frontend/requirements.txt
   ```
3. Copy environment configuration:
   ```bash
   cp .env.example .env
   ```
4. Start the FastAPI backend (Terminal 1):
   ```bash
   python -m uvicorn app.main:app --reload --port 8000
   ```
5. Start the Streamlit frontend (Terminal 2):
   ```bash
   streamlit run frontend/streamlit_app.py --server.port 8501
   ```
6. Open:
   - Streamlit UI: http://localhost:8501
   - Swagger API Docs: http://localhost:8000/docs

---

## 8. Docker Deployment

```mermaid
flowchart LR
    Browser["User Browser"] -->|"8501"| FE["frontend (Streamlit)"]
    Browser -->|"8000"| BE["backend (FastAPI)"]
    FE -->|"http://backend:8000"| BE
    BE -->|"http://ollama:11434 (private)"| OLL["ollama (qwen2.5:3b)"]
    Init["ollama-init"] -->|"Pull qwen2.5:3b"| OLL
    BE --- Storage[("storage_data volume")]
    BE --- HF[("hf_cache volume")]
    OLL --- OllamaVol[("ollama_data volume")]
```

### Start Services (CPU Default)
```bash
docker compose up --build
```
- The `ollama-init` service automatically pulls `qwen2.5:3b` into the `ollama_data` named volume on first boot, so subsequent restarts do not re-download models.
- Ollama is exposed **only** on the internal Compose network (`expose: 11434`), never publicly on host ports.
- Uploaded PDFs, SQLite metadata, and ChromaDB data persist in `storage_data` across `docker compose down` and `docker compose up`.

### Optional NVIDIA GPU Acceleration
```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

### Shutdown (Preserving Volumes)
```bash
docker compose down
```

---

## 9. Environment Variables

See [.env.example](.env.example):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `STORAGE_DIR` | `./storage` | Base directory for runtime uploads, ChromaDB, and metadata |
| `CHROMA_PATH` | `./storage/chroma_db` | Persistent ChromaDB directory |
| `METADATA_DB_PATH` | `./storage/metadata/documents.db` | SQLite document metadata registry path |
| `CHROMA_COLLECTION_NAME` | `rag_pdf_documents` | Isolated PDF collection name |
| `DEFAULT_WORKSPACE_ID` | `default` | Default workspace scope |
| `MAX_FILE_SIZE_MB` | `25` | Max uploaded PDF size in MB |
| `MAX_PDF_PAGES` | `200` | Max PDF pages accepted per file |
| `CHUNK_SIZE` | `500` | Recursive character chunk size |
| `CHUNK_OVERLAP` | `100` | Recursive character chunk overlap |
| `CANDIDATE_K` | `20` | Dense & BM25 candidate count |
| `RERANK_K` | `10` | Candidates passed to Cross-Encoder |
| `TOP_K` | `3` | Final evidence chunks returned |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformer model |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Cross-Encoder reranker model |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` (`http://ollama:11434` in Docker) | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `180` | HTTP timeout for LLM calls |
| `BACKEND_URL` | `http://127.0.0.1:8000` (`http://backend:8000` in Docker) | Backend URL used by Streamlit |

---

## 10. API Documentation & Examples

### Endpoints
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/`, `/health`, `/ollama/status`, `/vector-store/status` | Service, Ollama, and ChromaDB status |
| `POST` | `/documents/upload` | Upload, validate, extract, chunk, and index a PDF |
| `GET` | `/documents`, `/documents/{document_id}`, `/documents/{document_id}/status` | List and inspect uploaded PDFs |
| `GET` | `/documents/{document_id}/file` | Stream original PDF (`inline`) |
| `GET` | `/documents/{document_id}/pages/{page_number}`, `/pages/{page_number}/preview` | Read page text or PNG preview |
| `POST` | `/documents/{document_id}/reindex` | Re-extract and reindex stored PDF |
| `DELETE` | `/documents/{document_id}` | Delete PDF, embeddings, and invalidate BM25 cache |
| `GET` | `/chunks`, `/embeddings` | Inspect stored chunks & embedding info |
| `POST` | `/search/dense`, `/search/bm25`, `/search/hybrid`, `/search/rerank` | Scoped retrieval stages |
| `POST` | `/ask`, `/ask/verified` | Question answering (`generated` or `verified` mode) |

### Example Request (`POST /ask/verified`)
```json
{
    "question": "What is the annual leave policy?",
    "document_ids": ["document-123"],
    "top_k": 3,
    "answer_mode": "verified"
}
```

### Example Response
```json
{
    "question": "What is the annual leave policy?",
    "answer": "Employees receive 20 days of annual paid leave. [S1]",
    "model": "qwen2.5:3b",
    "answer_mode": "verified",
    "status": "quotes_verified",
    "source_verification": "verified",
    "claim_verification": "extractive_quotes_verified",
    "citations": [
        {
            "source_id": "S1",
            "document_id": "document-123",
            "chunk_id": "chunk-456",
            "source": "employee_handbook.pdf",
            "page_number": 12,
            "quote": "Employees receive 20 days of annual paid leave.",
            "verified": true
        }
    ],
    "retrieved_chunks": 3
}
```

---

## 11. Testing & Evaluation

### Running Automated Tests
```bash
# Fast unit, citation, retrieval-scoping, and FastAPI endpoint tests (mocked embeddings/Ollama)
pytest -m "not live_model" -v

# Live Hugging Face SentenceTransformer + Cross-Encoder tests (uses local HF cache or downloads once)
pytest -m live_model -v
```

### Observed Local Test Results
- `pytest -m "not live_model" -v`: **31 passed, 2 deselected in 3.21s** (covering PDF validation, encrypted/corrupt/scanned PDFs, chunk offsets and token-limit splitting, RRF math, BM25 cache invalidation, workspace isolation, 10-point PDF citation checks, prompt-injection resistance, Ollama error handling, and `BackendClient` communication).
- `pytest -m live_model -v` (with `HF_HUB_OFFLINE=1` against locally cached HF models): **2 passed, 31 deselected in 1.12s** (verifying real `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L6-v2` end-to-end hybrid reranking).
- Live Ollama (`qwen2.5:3b`) and `docker compose up --build` end-to-end container tests require running Ollama / Docker on the host (Docker and Git were not installed in the build environment).

### Evaluation Methodology
Evaluate retrieval and citation grounding across:
1. **Retrieval quality**: Compare Dense-only vs BM25-only vs Hybrid RRF vs Cross-Encoder top-k recall on exact codes/dates and paraphrased queries.
2. **Citation integrity**: Verify modified PDFs, wrong page numbers, tampered chunk hashes, and fabricated IDs are rejected with `verification_failed`.
3. **Abstention accuracy**: Test out-of-scope questions to verify the assistant returns the insufficient-evidence response instead of hallucinating.

---

## 12. Security, Privacy, Limitations & Future Improvements

### Security & Privacy
- **Local-First Processing**: Embeddings, reranking, vector search, and LLM inference run locally without paid external APIs.
- **Untrusted PDF Handling**: Embedded PDF scripts are never executed; system prompts instruct Qwen to treat extracted PDF text purely as data and ignore instructions inside PDFs.
- **Path & Workspace Controls**: Filenames are sanitized to basenames, file storage paths are checked against `UPLOAD_DIR`, and queries/citations verify `workspace_id` ownership.
- **Private Internal LLM Port**: Docker Compose keeps Ollama (`11434`) off public host ports.

### Known Limitations
- **Scanned PDFs Without Text Layer**: Scanned image-only PDFs are detected and rejected with `422 (ocr_required=true)` rather than silently mis-indexed (OCR via Tesseract is not enabled by default).
- **Workspace Scoping Without User Auth**: `workspace_id` isolates storage and queries cleanly, but there is no user login/JWT layer yet.
- **Single-Node Storage**: SQLite + embedded ChromaDB fit single-host deployments rather than horizontal multi-replica scaling.
- **CPU LLM Speed**: Running `qwen2.5:3b` on CPU takes longer than GPU inference.

### Future Improvements
- Optional OCR pipeline (`pytesseract` + `pdf2image` / PyMuPDF rendering) for scanned PDFs.
- JWT/OAuth authentication tying `workspace_id` to authenticated user accounts.
- Evaluation harness (RAGAS / golden PDF QA dataset) for automated regression scoring.
- Streaming token responses in Streamlit for lower perceived latency.

---

## 13. Screenshots

Place UI screenshots under `docs/screenshots/` once captured from your local Streamlit session (`http://localhost:8501`).

---

## 14. GitHub Publishing & Hugging Face Deployment

- **Hugging Face Spaces**: See [docs/huggingface_spaces.md](docs/huggingface_spaces.md) and `deploy/huggingface/` for the feasibility assessment and single-container Docker Space files.
- **GitHub Publishing** (after installing Git if not yet installed):
  ```bash
  git init -b main
  git status   # Confirm .venv/, storage/, chroma_db/, legacy_backup/, and .env are ignored
  git add .
  git commit -m "feat: implement DocuMind AI hybrid RAG PDF QA with verified page citations"
  git remote add origin https://github.com/<your-username>/hybrid-rag-pdf-verified-citations.git
  git push -u origin main
  ```
