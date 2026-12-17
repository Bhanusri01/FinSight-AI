"""Sentence Transformer embeddings and persistent Chroma vector storage."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import chromadb
import numpy as np

from src.rag.chunking import TextChunk

ROOT = Path(__file__).resolve().parents[2]
VECTOR_DIR = ROOT / "data" / "vector_store"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    """Minimal interface for an embedding backend."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Lazy local Sentence Transformers backend; model weights load on demand."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts with normalized MiniLM embeddings."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class VectorStore:
    """Persistent Chroma collection with content-addressed ingestion IDs."""

    def __init__(self, persist_dir: Path = VECTOR_DIR, embedder: Embedder | None = None,
                 collection_name: str = "financial_documents") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or SentenceTransformerEmbedder()
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"})

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Add new chunks only; returns the number actually inserted."""
        if not chunks:
            return 0
        unique_chunks = list({chunk.chunk_id: chunk for chunk in chunks}.values())
        existing = set(self.collection.get(ids=[chunk.chunk_id for chunk in unique_chunks])["ids"])
        fresh = [chunk for chunk in unique_chunks if chunk.chunk_id not in existing]
        if not fresh:
            return 0
        vectors = self.embedder.encode([chunk.text for chunk in fresh])
        self.collection.add(ids=[c.chunk_id for c in fresh], documents=[c.text for c in fresh],
                            metadatas=[c.metadata for c in fresh], embeddings=vectors.tolist())
        return len(fresh)

    def get_chunks(self, ids: list[str]) -> dict[str, list]:
        """Retrieve stored chunks by stable IDs."""
        return self.collection.get(ids=ids, include=["documents", "metadatas"])

    def search(self, query: str, top_k: int = 5,
               where: dict | None = None) -> list[dict]:
        """Return nearest chunks with cosine similarity and source metadata."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not query.strip() or self.collection.count() == 0:
            return []
        vector = self.embedder.encode([query])[0].tolist()
        result = self.collection.query(query_embeddings=[vector], n_results=min(top_k, self.collection.count()),
                                       where=where, include=["documents", "metadatas", "distances"])
        found = []
        for i, identifier in enumerate(result["ids"][0]):
            distance = float(result["distances"][0][i])
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            found.append({"id": identifier, "text": result["documents"][0][i],
                          "metadata": result["metadatas"][0][i],
                          "distance": distance, "similarity": similarity})
        return found
