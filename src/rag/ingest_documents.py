"""Build or update the persistent vector index from local public PDFs."""

from __future__ import annotations

from src.ingestion.document_loader import load_documents
from src.rag.chunking import chunk_pages
from src.rag.vector_store import VectorStore


def main() -> int:
    """Load local PDF pages, chunk them, and persist new vectors."""
    pages = load_documents()
    if not pages:
        print("No extractable PDF pages found in research/documents/.")
        return 0
    chunks = chunk_pages(pages)
    store = VectorStore()
    added = store.add_chunks(chunks)
    print(f"Loaded {len({page.source for page in pages})} documents, {len(pages)} pages, "
          f"{len(chunks)} chunks; indexed {added} new chunks.")
    print(f"Persistent vector store: {store.persist_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
