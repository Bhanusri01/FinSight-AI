"""Extract page-level text and provenance from public PDF documents."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_DIR = ROOT / "research" / "documents"


@dataclass(frozen=True)
class DocumentPage:
    """Text extracted from one PDF page with stable document provenance."""

    text: str
    source: str
    page: int
    document_id: str
    metadata: dict[str, str]


def load_pdf(path: Path) -> list[DocumentPage]:
    """Extract nonempty pages from one PDF; unreadable PDFs produce no pages."""
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        reader = PdfReader(path, strict=False)
        pages: list[DocumentPage] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                content = (page.extract_text() or "").strip()
            except Exception as exc:  # damaged page should not hide other pages
                LOGGER.warning("Could not extract %s page %d: %s", path.name, page_number, exc)
                continue
            if content:
                pages.append(DocumentPage(
                    text=content, source=path.name, page=page_number,
                    document_id=digest,
                    metadata={"source": path.name, "page": str(page_number), "document_id": digest},
                ))
        if not pages:
            LOGGER.warning("PDF has no extractable text: %s", path)
        return pages
    except Exception as exc:
        LOGGER.warning("Skipping unreadable PDF %s: %s", path, exc)
        return []


def load_documents(directory: Path = DOCUMENT_DIR) -> list[DocumentPage]:
    """Load all PDFs in a directory, preserving source name and 1-based pages."""
    if not directory.exists():
        LOGGER.warning("Document directory does not exist: %s", directory)
        return []
    pages: list[DocumentPage] = []
    for path in sorted((item for item in directory.iterdir()
                        if item.is_file() and item.suffix.lower() == ".pdf")):
        pages.extend(load_pdf(path))
    return pages
