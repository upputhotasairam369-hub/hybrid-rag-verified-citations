from app.services.text_chunker import chunk_documents


def test_recursive_chunking_preserves_page_metadata_and_offsets():
    page_1_text = (
        "Section 1: Annual Leave\n\n"
        + "Employees receive 20 days of annual paid leave every calendar year. " * 6
    )
    page_2_text = (
        "Section 2: Remote Work\n\n"
        + "Employees must connect through the corporate VPN when working remotely. " * 6
    )
    pages = [
        {
            "document_id": "doc-123",
            "workspace_id": "default",
            "source": "handbook.pdf",
            "file_hash": "abc123hash",
            "page_number": 1,
            "content": page_1_text,
        },
        {
            "document_id": "doc-123",
            "workspace_id": "default",
            "source": "handbook.pdf",
            "file_hash": "abc123hash",
            "page_number": 2,
            "content": page_2_text,
        },
    ]

    chunks = chunk_documents(
        pages,
        chunk_size=180,
        chunk_overlap=30,
        max_tokens=200,
        token_counter=lambda s: len(s.split()),
    )

    assert len(chunks) >= 4
    page_text_map = {1: page_1_text, 2: page_2_text}

    for idx, chunk in enumerate(chunks, start=1):
        assert chunk["document_id"] == "doc-123"
        assert chunk["file_hash"] == "abc123hash"
        assert chunk["source"] == "handbook.pdf"
        assert chunk["chunk_index"] == idx
        assert chunk["page_number"] in (1, 2)
        src_text = page_text_map[chunk["page_number"]]
        assert (
            src_text[chunk["start_index"] : chunk["end_index"]]
            == chunk["content"]
        )
        assert chunk["character_count"] == len(chunk["content"])

    # Deterministic chunk IDs across repeated invocations.
    chunks_repeat = chunk_documents(
        pages,
        chunk_size=180,
        chunk_overlap=30,
        max_tokens=200,
        token_counter=lambda s: len(s.split()),
    )
    assert [c["chunk_id"] for c in chunks] == [c["chunk_id"] for c in chunks_repeat]


def test_oversized_chunk_is_split_below_token_limit():
    # Single chunk has 120 words; enforce max_tokens=25 so it must split further.
    dense_text = " ".join(f"token{i}" for i in range(120))
    pages = [
        {
            "document_id": "doc-tok",
            "workspace_id": "default",
            "source": "dense.pdf",
            "file_hash": "hash-tok",
            "page_number": 1,
            "content": dense_text,
        }
    ]

    chunks = chunk_documents(
        pages,
        chunk_size=500,
        chunk_overlap=50,
        max_tokens=25,
        token_counter=lambda s: len(s.split()),
    )

    assert len(chunks) > 4
    for chunk in chunks:
        assert len(chunk["content"].split()) <= 25
        assert dense_text[chunk["start_index"] : chunk["end_index"]] == chunk["content"]
