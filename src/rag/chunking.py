"""Page-aware text chunking with configurable size and overlap."""

from __future__ import annotations

from dataclasses import dataclass

from src.ingestion.document_loader import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    """A searchable text segment and its source metadata."""

    chunk_id: str
    text: str
    source: str
    page: int
    document_id: str
    chunk_index: int

    @property
    def metadata(self) -> dict[str, str | int]:
        """Metadata accepted by ChromaDB."""
        return {"source": self.source, "page": self.page,
                "document_id": self.document_id, "chunk_index": self.chunk_index}


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split at paragraph/sentence boundaries where possible, with overlap."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        hard_end = min(start + chunk_size, len(normalized))
        end = hard_end
        if hard_end < len(normalized):
            boundary = max(normalized.rfind(". ", start, hard_end),
                           normalized.rfind("; ", start, hard_end),
                           normalized.rfind(" ", start, hard_end))
            if boundary > start + chunk_size // 2:
                end = boundary + (1 if normalized[boundary] in ".;" else 0)
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        next_start = max(start + 1, end - overlap)
        while next_start < end and normalized[next_start] != " ":
            next_start += 1
        start = next_start
    return chunks


def chunk_pages(pages: list[DocumentPage], chunk_size: int = 1000,
                overlap: int = 150) -> list[TextChunk]:
    """Chunk pages independently, retaining page and document identity."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks: list[TextChunk] = []
    for page in pages:
        for index, text in enumerate(_split_text(page.text, chunk_size, overlap)):
            chunks.append(TextChunk(
                chunk_id=f"{page.document_id}:{page.source}:{page.page}:{index}", text=text,
                source=page.source, page=page.page, document_id=page.document_id,
                chunk_index=index,
            ))
    return chunks
