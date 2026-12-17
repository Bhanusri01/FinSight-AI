"""Configurable semantic retrieval with relevance thresholds and citations."""

from __future__ import annotations

from dataclasses import dataclass

from src.rag.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """Relevant passage and its source citation metadata."""

    text: str
    source: str
    page: int
    similarity: float
    chunk_id: str


class Retriever:
    """Search a vector store and suppress low-relevance context."""

    def __init__(self, store: VectorStore, top_k: int = 5, min_similarity: float = 0.5) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, question: str, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        """Retrieve chunks with page/document references, or an empty list."""
        matches = self.store.search(question, top_k=self.top_k, where=metadata_filter)
        return [RetrievedChunk(text=item["text"], source=str(item["metadata"]["source"]),
                               page=int(item["metadata"]["page"]),
                               similarity=float(item["similarity"]), chunk_id=item["id"])
                for item in matches if float(item["similarity"]) >= self.min_similarity]
