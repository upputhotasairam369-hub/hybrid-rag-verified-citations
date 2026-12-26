from pathlib import Path

import pytest

from app.services.pdf_loader import (
    PDFCorruptedError,
    PDFEncryptedError,
    PDFOCRRequiredError,
    PDFTooLargeError,
    PDFValidationError,
    extract_pdf_page_text,
    validate_and_extract_pdf_bytes,
)
from tests.conftest import make_scanned_blank_pdf_bytes, make_synthetic_pdf_bytes


def test_valid_pdf_extraction():
    pdf_bytes = make_synthetic_pdf_bytes(
        [
            "Page one annual leave is 20 days.",
            "Page two remote work requires VPN.",
        ]
    )
    result = validate_and_extract_pdf_bytes(
        file_bytes=pdf_bytes,
        filename="../nested/handbook.pdf",
        max_file_size_bytes=5 * 1024 * 1024,
        max_pdf_pages=50,
    )
    assert result.filename == "handbook.pdf"
    assert result.page_count == 2
    assert result.extractable_pages == 2
    assert result.pages[0].page_number == 1
    assert "annual leave is 20 days" in result.pages[0].content
    assert result.pages[1].page_number == 2
    assert "VPN" in result.pages[1].content


def test_invalid_file_extension():
    with pytest.raises(PDFValidationError) as exc:
        validate_and_extract_pdf_bytes(
            file_bytes=b"hello",
            filename="notes.txt",
            max_file_size_bytes=1024 * 1024,
            max_pdf_pages=10,
        )
    assert exc.value.status_code == 400


def test_empty_file_rejected():
    with pytest.raises(PDFValidationError) as exc:
        validate_and_extract_pdf_bytes(
            file_bytes=b"",
            filename="empty.pdf",
            max_file_size_bytes=1024 * 1024,
            max_pdf_pages=10,
        )
    assert exc.value.status_code == 400


def test_corrupted_pdf_rejected():
    with pytest.raises(PDFCorruptedError):
        validate_and_extract_pdf_bytes(
            file_bytes=b"not a real pdf binary",
            filename="corrupt.pdf",
            max_file_size_bytes=1024 * 1024,
            max_pdf_pages=10,
        )

    with pytest.raises(PDFCorruptedError):
        validate_and_extract_pdf_bytes(
            file_bytes=b"%PDF-1.7\ncorrupted body",
            filename="corrupt2.pdf",
            max_file_size_bytes=1024 * 1024,
            max_pdf_pages=10,
        )


def test_encrypted_pdf_rejected():
    encrypted_bytes = make_synthetic_pdf_bytes(
        ["Secret policy text."],
        encrypt_password="secret",
    )
    with pytest.raises(PDFEncryptedError):
        validate_and_extract_pdf_bytes(
            file_bytes=encrypted_bytes,
            filename="locked.pdf",
            max_file_size_bytes=1024 * 1024,
            max_pdf_pages=10,
        )


def test_scanned_pdf_requires_ocr():
    scanned_bytes = make_scanned_blank_pdf_bytes(num_pages=2)
    with pytest.raises(PDFOCRRequiredError) as exc:
        validate_and_extract_pdf_bytes(
            file_bytes=scanned_bytes,
            filename="scanned.pdf",
            max_file_size_bytes=1024 * 1024,
            max_pdf_pages=10,
        )
    assert exc.value.page_count == 2


def test_oversized_pdf_by_bytes_and_pages():
    pdf_bytes = make_synthetic_pdf_bytes(["One", "Two", "Three"])

    with pytest.raises(PDFTooLargeError):
        validate_and_extract_pdf_bytes(
            file_bytes=pdf_bytes,
            filename="big.pdf",
            max_file_size_bytes=100,
            max_pdf_pages=10,
        )

    with pytest.raises(PDFTooLargeError):
        validate_and_extract_pdf_bytes(
            file_bytes=pdf_bytes,
            filename="many_pages.pdf",
            max_file_size_bytes=5 * 1024 * 1024,
            max_pdf_pages=2,
        )


def test_empty_page_preserved_and_page_lookup(tmp_path: Path):
    pdf_bytes = make_synthetic_pdf_bytes(["", "Content only on page two."])
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)

    result = validate_and_extract_pdf_bytes(
        file_bytes=pdf_bytes,
        filename="sample.pdf",
        max_file_size_bytes=5 * 1024 * 1024,
        max_pdf_pages=10,
    )
    assert result.page_count == 2
    assert result.extractable_pages == 1

    page2_text, total = extract_pdf_page_text(pdf_path, 2)
    assert total == 2
    assert "Content only on page two." in page2_text
