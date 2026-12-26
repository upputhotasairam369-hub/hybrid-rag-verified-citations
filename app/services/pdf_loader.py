from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf


class PDFValidationError(ValueError):
    """Base error raised when an uploaded PDF fails validation."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class PDFTooLargeError(PDFValidationError):
    """Raised when a PDF exceeds size or page-count limits."""

    def __init__(self, message: str):
        super().__init__(message, status_code=413)


class PDFEncryptedError(PDFValidationError):
    """Raised when a PDF is encrypted or password-protected."""

    def __init__(self, message: str):
        super().__init__(message, status_code=422)


class PDFCorruptedError(PDFValidationError):
    """Raised when a file cannot be parsed as a valid PDF."""

    def __init__(self, message: str):
        super().__init__(message, status_code=422)


class PDFOCRRequiredError(PDFValidationError):
    """Raised when a PDF has pages but no extractable text layer."""

    def __init__(self, message: str, page_count: int = 0):
        super().__init__(message, status_code=422)
        self.page_count = page_count


@dataclass(frozen=True)
class ExtractedPDFPage:
    page_number: int
    content: str


@dataclass(frozen=True)
class PDFExtractionResult:
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    extractable_pages: int
    pages: list[ExtractedPDFPage]


def sanitize_pdf_filename(filename: str | None) -> str:
    """Return a safe basename and verify the .pdf extension."""
    if not filename or not filename.strip():
        raise PDFValidationError("Filename cannot be empty.", status_code=400)

    clean_name = Path(filename.strip()).name
    if clean_name in {"", ".", ".."} or Path(clean_name).suffix.lower() != ".pdf":
        raise PDFValidationError(
            "Invalid file type. Only .pdf files are supported.",
            status_code=400,
        )
    return clean_name


def calculate_sha256(file_bytes: bytes) -> str:
    """Compute SHA-256 hex checksum of raw PDF bytes."""
    return sha256(file_bytes).hexdigest()


def normalize_extracted_text(text: str) -> str:
    """Normalize line endings deterministically without altering character offsets."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract normalized text from a single PyMuPDF page."""
    return normalize_extracted_text(page.get_text("text"))


def _open_pdf_document(
    *,
    file_bytes: bytes | None = None,
    file_path: Path | None = None,
) -> pymupdf.Document:
    """Open a PDF cleanly and reject corrupted or encrypted documents."""
    try:
        if file_bytes is not None:
            if not file_bytes.lstrip().startswith(b"%PDF-"):
                raise PDFCorruptedError(
                    "Invalid PDF file header. File does not appear to be a valid PDF."
                )
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        elif file_path is not None:
            doc = pymupdf.open(str(file_path))
        else:
            raise ValueError("Either file_bytes or file_path must be provided.")
    except PDFValidationError:
        raise
    except Exception as error:
        raise PDFCorruptedError(
            f"Unable to read PDF document (file may be corrupted): {error}"
        ) from error

    if doc.is_encrypted or doc.needs_pass:
        doc.close()
        raise PDFEncryptedError(
            "Encrypted or password-protected PDFs are not supported."
        )

    return doc


def validate_and_extract_pdf_bytes(
    file_bytes: bytes,
    filename: str | None,
    max_file_size_bytes: int,
    max_pdf_pages: int,
) -> PDFExtractionResult:
    """Validate uploaded PDF bytes and extract text page by page."""
    clean_name = sanitize_pdf_filename(filename)

    if not file_bytes:
        raise PDFValidationError("Uploaded PDF file is empty.", status_code=400)

    file_size = len(file_bytes)
    if file_size > max_file_size_bytes:
        max_mb = max_file_size_bytes // (1024 * 1024)
        raise PDFTooLargeError(
            f"PDF exceeds maximum allowed size of {max_mb} MB."
        )

    file_hash = calculate_sha256(file_bytes)
    doc = _open_pdf_document(file_bytes=file_bytes)

    try:
        page_count = doc.page_count
        if page_count == 0:
            raise PDFCorruptedError("PDF contains zero pages.")
        if page_count > max_pdf_pages:
            raise PDFTooLargeError(
                f"PDF has {page_count} pages, exceeding the limit of {max_pdf_pages} pages."
            )

        pages: list[ExtractedPDFPage] = []
        extractable_pages = 0

        for zero_based_idx in range(page_count):
            page = doc.load_page(zero_based_idx)
            page_text = _extract_page_text(page)
            if page_text.strip():
                extractable_pages += 1
            pages.append(
                ExtractedPDFPage(
                    page_number=zero_based_idx + 1,
                    content=page_text,
                )
            )
    finally:
        doc.close()

    if extractable_pages == 0:
        raise PDFOCRRequiredError(
            "No extractable text layer found in PDF. This appears to be a "
            "scanned PDF and requires OCR before indexing.",
            page_count=page_count,
        )

    return PDFExtractionResult(
        filename=clean_name,
        file_hash=file_hash,
        file_size_bytes=file_size,
        page_count=page_count,
        extractable_pages=extractable_pages,
        pages=pages,
    )


def extract_pdf_pages_from_file(file_path: Path) -> list[ExtractedPDFPage]:
    """Extract all pages from a stored PDF using the exact ingestion pipeline."""
    doc = _open_pdf_document(file_path=file_path)
    try:
        return [
            ExtractedPDFPage(
                page_number=idx + 1,
                content=_extract_page_text(doc.load_page(idx)),
            )
            for idx in range(doc.page_count)
        ]
    finally:
        doc.close()


def extract_pdf_page_text(file_path: Path, page_number: int) -> tuple[str, int]:
    """Extract text for a 1-indexed page along with total page count."""
    if page_number < 1:
        raise PDFValidationError("Page number must be at least 1.", status_code=400)

    doc = _open_pdf_document(file_path=file_path)
    try:
        total_pages = doc.page_count
        if page_number > total_pages:
            raise PDFValidationError(
                f"Page {page_number} does not exist (document has {total_pages} pages).",
                status_code=404,
            )
        page_text = _extract_page_text(doc.load_page(page_number - 1))
        return page_text, total_pages
    finally:
        doc.close()
