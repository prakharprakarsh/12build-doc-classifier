"""Turn raw bytes into text + layout signals.

The file type is sniffed from magic bytes first; the caller's mime_type / file name are only
hints (they are often wrong). Bounded work: at most `max_pages` pages / `max_chars` characters,
because the first pages carry almost all of the class signal and Lambda time is money.

Image-only documents (scans, rasterised drawings) yield no text. That is a valid outcome, not an
error: the classifier still has the file name and layout signals (`text_extracted=False`).
In production an OCR step (Amazon Textract) would slot in here; see README.
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass

from .errors import ExtractionError, UnsupportedDocumentError

logger = logging.getLogger(__name__)

_IMAGE_MAGIC = {
    b"\x89PNG": "png",
    b"\xff\xd8\xff": "jpeg",
    b"II*\x00": "tiff",
    b"MM\x00*": "tiff",
}


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    page_count: int
    detected_type: str  # pdf | docx | text | png | jpeg | tiff

    @property
    def text_extracted(self) -> bool:
        return len(self.text.strip()) >= 20


def sniff_type(content: bytes, mime_hint: str | None = None, file_name: str | None = None) -> str:
    head = content[:8]
    if head.startswith(b"%PDF"):
        return "pdf"
    for magic, kind in _IMAGE_MAGIC.items():
        if head.startswith(magic):
            return kind
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                if "word/document.xml" in zf.namelist():
                    return "docx"
        except zipfile.BadZipFile:
            pass
        raise UnsupportedDocumentError("zip container that is not a .docx")
    hint = (mime_hint or "").lower()
    name = (file_name or "").lower()
    if hint.startswith("text/") or name.endswith((".txt", ".csv")):
        return "text"
    raise UnsupportedDocumentError("unsupported or unrecognised document type")


def extract(
    content: bytes,
    mime_hint: str | None = None,
    file_name: str | None = None,
    max_pages: int = 15,
    max_chars: int = 20_000,
) -> ExtractedDocument:
    if not content:
        raise ExtractionError("document is empty")
    kind = sniff_type(content, mime_hint, file_name)
    if kind == "pdf":
        text, pages = _extract_pdf(content, max_pages)
    elif kind == "docx":
        text, pages = _extract_docx(content), 1
    elif kind == "text":
        text, pages = content.decode("utf-8", errors="replace"), 1
    else:  # image: no OCR in this service (yet)
        text, pages = "", 1
    return ExtractedDocument(text=text[:max_chars], page_count=max(pages, 1), detected_type=kind)


def _extract_pdf(content: bytes, max_pages: int) -> tuple[str, int]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("PDF is password protected")
        page_count = len(reader.pages)
        parts = []
        for page in reader.pages[:max_pages]:
            try:
                parts.append(page.extract_text() or "")
            except Exception as exc:  # one broken page should not fail the document
                logger.warning("pdf page extraction failed: %s", type(exc).__name__)
        return "\n".join(parts), page_count
    except ExtractionError:
        raise
    except (PdfReadError, ValueError, KeyError) as exc:
        raise ExtractionError(f"could not parse PDF: {type(exc).__name__}") from exc


def _extract_docx(content: bytes) -> str:
    import docx

    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as exc:
        raise ExtractionError(f"could not parse DOCX: {type(exc).__name__}") from exc
    parts = [p.text for p in document.paragraphs if p.text]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)
