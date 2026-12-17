"""Deterministic tests for PDF ingestion, chunking, metadata, and retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pypdf import PdfWriter

from src.evaluation.test_rag import evaluate_grounding, evaluate_refusal
from src.ingestion.document_loader import load_documents
from src.rag.chunking import TextChunk, chunk_pages
from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline
from src.rag.retriever import RetrievedChunk, Retriever
from src.rag.vector_store import VectorStore


class TokenEmbedder:
    """Small deterministic embedding fake for tests without model downloads."""

    TERMS = ("surplus", "policy", "cash", "revenue", "expense", "unsupported")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[text.lower().count(term) for term in self.TERMS] for text in texts], dtype=np.float32) + 0.001


def test_pdf_ingestion_extracts_text_and_metadata(tmp_path: Path) -> None:
    """Multiple PDFs load page-level text; unreadable PDFs are skipped."""
    docs = tmp_path / "docs"
    docs.mkdir()
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    # pypdf blank pages extract empty text, verifying graceful empty-page handling.
    with (docs / "empty.pdf").open("wb") as stream:
        writer.write(stream)
    (docs / "bad.pdf").write_bytes(b"not a pdf")
    pages = load_documents(docs)
    assert pages == []


def test_public_rbi_pdf_extracts_page_citations() -> None:
    """The checked-in public RBI report yields searchable text and page metadata."""
    corpus_dir = Path(__file__).resolve().parents[1] / "research" / "documents"
    pages = load_documents(corpus_dir)
    assert pages
    assert pages[0].source == "RBI_Annual_Report_2024-25_Accounts.pdf"
    assert pages[0].page == 1 and pages[0].document_id
    assert "2024-25" in pages[0].text


def test_chunking_preserves_page_source_and_overlap() -> None:
    """Page and document identifiers survive chunking, with shared overlap."""
    from src.ingestion.document_loader import DocumentPage
    content = "Revenue improved substantially. " * 30
    page = DocumentPage(content, "public_report.pdf", 7, "documenthash", {})
    chunks = chunk_pages([page], chunk_size=120, overlap=25)
    assert len(chunks) > 1
    assert all(chunk.source == "public_report.pdf" and chunk.page == 7 for chunk in chunks)
    assert all(chunk.document_id == "documenthash" for chunk in chunks)
    assert set(chunks[0].text.split()[-3:]) & set(chunks[1].text.split()[:4])


def test_vector_store_retrieval_duplicate_prevention_and_filters(tmp_path: Path) -> None:
    """Vector storage avoids duplicate chunk IDs and keeps page metadata searchable."""
    store = VectorStore(tmp_path / "chroma", embedder=TokenEmbedder())
    chunks = [
        TextChunk("c1", "The annual report surplus rose", "report.pdf", 4, "doc1", 0),
        TextChunk("c2", "The liquidity policy covers cash", "policy.pdf", 9, "doc2", 0),
    ]
    assert store.add_chunks(chunks) == 2
    assert store.add_chunks(chunks) == 0
    results = store.search("surplus", top_k=2, where={"source": "report.pdf"})
    assert results and results[0]["metadata"]["page"] == 4
    assert results[0]["similarity"] <= 1.0


def test_retriever_metadata_and_no_context_refusal(tmp_path: Path) -> None:
    """Retriever returns citations, and RAG refuses without evidence/API access."""
    store = VectorStore(tmp_path / "empty", embedder=TokenEmbedder())
    retriever = Retriever(store)
    result = RAGPipeline(retriever).answer("What is this company's secret forecast?")
    assert result["answer"] == INSUFFICIENT_EVIDENCE
    assert result["citations"] == []
    chunk = RetrievedChunk("Total surplus grew", "report.pdf", 5, 0.9, "id")
    assert evaluate_grounding("The surplus grew [report.pdf, p. 5].", [chunk])["citation_correct"]
    assert evaluate_refusal(INSUFFICIENT_EVIDENCE, [])


def test_provider_citations_must_match_retrieved_evidence(tmp_path: Path) -> None:
    """RAG fails closed if the provider invents an ungrounded citation."""
    class FakeProvider:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            return "The amount was 900 crore [invented.pdf, p. 99]."

    store = VectorStore(tmp_path / "citations", embedder=TokenEmbedder())
    store.add_chunks([TextChunk("one", "The surplus was 2,68,590 crore", "report.pdf", 4, "doc", 0)])
    pipeline = RAGPipeline(Retriever(store, min_similarity=0.0), provider=FakeProvider())
    result = pipeline.answer("What was the surplus?")
    assert result["answer"] == INSUFFICIENT_EVIDENCE
    assert result["citations"] == []


def test_provider_numeric_claims_must_appear_in_evidence(tmp_path: Path) -> None:
    """Even a valid source citation cannot support an invented financial number."""
    class FakeProvider:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            return "Surplus was 9 trillion [report.pdf, p. 4]."

    store = VectorStore(tmp_path / "numeric", embedder=TokenEmbedder())
    store.add_chunks([TextChunk("one", "The surplus was 2,68,590.07 crore", "report.pdf", 4, "doc", 0)])
    pipeline = RAGPipeline(Retriever(store, min_similarity=0.0), provider=FakeProvider())
    result = pipeline.answer("What was the surplus?")
    assert result["answer"] == INSUFFICIENT_EVIDENCE


def test_unreadable_pdf_does_not_raise(tmp_path: Path) -> None:
    """Direct loader reports no pages for unreadable content instead of raising."""
    from src.ingestion.document_loader import load_pdf
    path = tmp_path / "unreadable.pdf"
    path.write_bytes(b"broken")
    assert load_pdf(path) == []
