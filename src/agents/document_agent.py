"""Adapter node for the existing document RAG pipeline."""

from __future__ import annotations

from typing import Any

from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore


class DocumentResearchAgent:
    """Retrieve document evidence and keep citations separate from explanations."""

    def __init__(self, pipeline: RAGPipeline | None = None) -> None:
        self.pipeline = pipeline or RAGPipeline(Retriever(VectorStore()))

    def run(self, question: str) -> dict[str, Any]:
        """Run RAG; retain evidence-only results if a configured LLM is unavailable."""
        try:
            result = self.pipeline.answer(question)
        except Exception as exc:
            # Reuse the same Retriever when model generation is unavailable; do not invent an answer.
            try:
                chunks = self.pipeline.retriever.retrieve(question)
            except Exception:
                raise exc
            if not chunks:
                return {"answer": INSUFFICIENT_EVIDENCE, "citations": [], "chunks": [],
                        "generation_error": str(exc)}
            result = {"answer": INSUFFICIENT_EVIDENCE, "citations": [], "chunks": chunks,
                      "generation_error": str(exc)}
        chunks = result.get("chunks", [])
        evidence = [{"kind": "document", "source": chunk.source, "page": chunk.page,
                     "text": chunk.text, "similarity": chunk.similarity,
                     "chunk_id": chunk.chunk_id} for chunk in chunks]
        return {**result, "evidence": evidence}
