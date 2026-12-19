"""Configurable semantic retrieval with relevance thresholds and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag.vector_store import VectorStore

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "to", "was", "what", "which",
    "with",
}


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
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, question: str, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        """Retrieve chunks with page/document references, or an empty list."""
        matches = self.store.search(question, top_k=max(self.top_k * 10, 25), where=metadata_filter)
        query_terms = _content_terms(question)
        query_years = {term for term in query_terms if re.fullmatch(r"20\d{2}-\d{2}", term)}
        candidates: list[tuple[float, int, RetrievedChunk]] = []
        for rank, item in enumerate(matches):
            similarity = float(item["similarity"])
            document_terms = _content_terms(item["text"])
            overlap = len(query_terms & document_terms)
            overlap_ratio = overlap / max(len(query_terms), 1)
            lexical_match = (
                similarity >= self.min_similarity * 0.8
                and overlap >= min(2, len(query_terms))
                and overlap_ratio >= 0.5
            )
            if similarity >= self.min_similarity or lexical_match:
                chunk = RetrievedChunk(
                    text=item["text"], source=str(item["metadata"]["source"]),
                    page=int(item["metadata"]["page"]), similarity=similarity,
                    chunk_id=item["id"],
                )
                source_years = {
                    term for term in _content_terms(chunk.source)
                    if re.fullmatch(r"20\d{2}-\d{2}", term)
                }
                score = 0.7 * similarity + 0.3 * overlap_ratio
                if query_years & source_years:
                    score += 0.15
                candidates.append((score, rank, chunk))

        candidates.sort(key=lambda candidate: (-candidate[0], candidate[1]))
        retrieved: list[RetrievedChunk] = []
        seen_pages: set[tuple[str, int]] = set()
        for _score, _rank, chunk in candidates:
            page_ref = (chunk.source, chunk.page)
            if page_ref in seen_pages:
                continue
            seen_pages.add(page_ref)
            retrieved.append(chunk)
            if len(retrieved) == self.top_k:
                break
        return retrieved


def _content_terms(text: str) -> set[str]:
    """Extract useful exact-match terms for low-confidence semantic candidates."""
    normalized = re.sub(r"(?<=\d)[\u2013\u2014](?=\d)", "-", text.casefold())
    return {
        term for term in re.findall(r"[a-z]+|\d+(?:[-.]\d+)*", normalized)
        if term not in _STOPWORDS and len(term) > 1
    }
