# System Architecture & Pipeline Diagrams

This document details the technical architecture of **DocuMind AI — Hybrid RAG Pipeline with PDF Question Answering and Verified Citations**.

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    User["User (Web Browser)"] -->|"HTTP :8501"| UI["Streamlit Frontend (frontend/streamlit_app.py)"]
    UI -->|"HTTP REST API"| API["FastAPI Backend (app/main.py :8000)"]

    subgraph BackendServices["FastAPI Application Layer"]
        API --> DocSvc["Document Service & SQLite Registry"]
        API --> PDFLoader["PyMuPDF Page Extractor"]
        API --> Chunker["Page-Aware Recursive Chunker"]
        API --> Retriever["Hybrid Search + Reranker"]
        API --> Citation["PDF Page & Hash Citation Verifier"]
        API --> OllamaClient["HTTPX Ollama Client"]
    end

    DocSvc -->|"Metadata & Status"| SQLite[("SQLite (documents.db)")]
    DocSvc -->|"Original PDF Bytes"| Uploads[("Uploaded PDFs (storage/uploads)")]
    Retriever -->|"Dense Cosine Query"| Chroma[("ChromaDB PersistentClient")]
    Retriever -->|"Sparse Token Index"| BM25["BM25Plus Cache (In-Memory)"]
    OllamaClient -->|"POST /api/chat (Internal)"| Ollama["Ollama Engine (qwen2.5:3b :11434)"]
    Citation -->|"Re-reads PDF Page & SHA-256"| Uploads
```

## 2. PDF Ingestion Pipeline

```mermaid
flowchart TD
    Upload["POST /documents/upload (UploadFile)"] --> Validate["Validate .pdf extension, size, magic header, encryption"]
    Validate -->|"Invalid / Encrypted / Oversized"| Err4xx["Return 400 / 413 / 422 Error"]
    Validate --> Hash["Compute SHA-256 File Checksum"]
    Hash --> DupCheck{"Duplicate in Workspace?"}
    DupCheck -->|"Yes"| Err409["Return 409 Conflict"]
    DupCheck -->|"No"| Extract["Extract Text Page-by-Page (PyMuPDF)"]
    Extract --> OCRCheck{"Extractable Pages > 0?"}
    OCRCheck -->|"No (Scanned PDF)"| ErrOCR["Return 422 (ocr_required=true)"]
    OCRCheck -->|"Yes"| Chunk["Page-Wise RecursiveCharacterTextSplitter + Token Guard"]
    Chunk --> Embed["Generate 384-d Embeddings (all-MiniLM-L6-v2)"]
    Embed --> Store["Upsert to ChromaDB + Save PDF + Register in SQLite"]
    Store --> Invalidate["Invalidate BM25 Cache"]
```

## 3. Hybrid Retrieval & Cross-Encoder Reranking Pipeline

```mermaid
flowchart TD
    Query["User Question + Selected document_ids"] --> Scope["Resolve Authorized Indexed PDFs"]
    Scope --> Dense["Dense Search (ChromaDB Cosine, candidate_k=20)"]
    Scope --> Sparse["Sparse Search (BM25Plus Tokenized, candidate_k=20)"]
    Dense --> RRF["Reciprocal Rank Fusion (rrf_k=60, Deduplicate by chunk_id)"]
    Sparse --> RRF
    RRF --> TopRerank["Top rerank_k=10 Candidates"]
    TopRerank --> CrossEnc["Cross-Encoder Reranker (ms-marco-MiniLM-L6-v2)"]
    CrossEnc --> TopK["Top K=3 Evidence Passages with PDF Metadata"]
```

## 4. Citation Verification Workflow

```mermaid
flowchart TD
    TopK["Top K Evidence (S1, S2, S3)"] --> Mode{"Answer Mode"}
    Mode -->|"Strict Verified (/ask/verified)"| Select["Qwen Selects source_ids + sufficient_evidence"]
    Mode -->|"Generated (/ask)"| Generate["Qwen Generates answer + source_ids + sufficient_evidence"]
    Select --> Suff{"sufficient_evidence?"}
    Generate --> Suff
    Suff -->|"False or Empty"| Abstain["Abstain: Insufficient Information Message"]
    Suff -->|"True"| VerifyLoop["For Each Cited source_id"]
    VerifyLoop --> Checks["Verify: source_id exists, workspace authorized, PDF on disk, SHA-256 matches, page exists, offsets valid, exact quote match, chunk_id hash matches"]
    Checks -->|"Any Check Fails"| Reject["Reject: status=verification_failed"]
    Checks -->|"All Pass"| Output["Return Verified Page-Level Citations"]
```

## 5. Docker Compose Deployment Architecture

```mermaid
flowchart LR
    Browser["User Browser"] -->|"localhost:8501"| FE["frontend container (Streamlit)"]
    Browser -->|"localhost:8000/docs & PDF links"| BE["backend container (FastAPI)"]
    FE -->|"http://backend:8000"| BE
    BE -->|"http://ollama:11434 (private)"| OLL["ollama container (qwen2.5:3b)"]
    Init["ollama-init container"] -->|"ollama pull qwen2.5:3b"| OLL
    BE --- V1[("storage_data:/app/storage")]
    BE --- V2[("hf_cache:/root/.cache/huggingface")]
    OLL --- V3[("ollama_data:/root/.ollama")]
```
