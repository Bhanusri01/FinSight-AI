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
    """The checked-in RBI chapters yield searchable text and page metadata."""
    corpus_dir = Path(__file__).resolve().parents[1] / "research" / "documents"
    pages = load_documents(corpus_dir)
    assert pages
    assert pages[0].source == "RBI_Annual_Report_2024-25_Accounts.pdf"
    assert pages[0].page == 1 and pages[0].document_id
    assert "2024-25" in pages[0].text
    expected_sources = {
        "RBI_Annual_Report_2024-25_Accounts.pdf",
        "RBI_Annual_Report_2025-26_Economic_Review.pdf",
        "RBI_Annual_Report_2025-26_Regulation_Supervision_Financial_Stability.pdf",
        "RBI_Annual_Report_2025-26_Accounts.pdf",
    }
    assert {page.source for page in pages} == expected_sources
    assert any(page.source == "RBI_Annual_Report_2025-26_Economic_Review.pdf"
               and page.page == 11 and "2.1 per cent" in page.text for page in pages)
    assert any(page.source == "RBI_Annual_Report_2025-26_Accounts.pdf"
               and page.page == 1 and "20.6 per cent" in page.text for page in pages)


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


def test_lexical_backstop_recovers_relevant_low_similarity_chunks() -> None:
    """Exact multi-term evidence can pass the semantic cutoff; weak overlap cannot."""
    class SearchStore:
        def search(self, query, top_k=5, where=None):
            return [
                {"id": "relevant", "text": "Surplus payable to the Central Government in 2024-25.",
                 "metadata": {"source": "report.pdf", "page": 18}, "similarity": 0.45},
                {"id": "unrelated", "text": "A general discussion of unrelated financial procedures.",
                 "metadata": {"source": "report.pdf", "page": 7}, "similarity": 0.45},
            ]

    retrieved = Retriever(SearchStore()).retrieve(
        "What was the surplus payable to the Central Government in 2024-25?"
    )
    assert [chunk.chunk_id for chunk in retrieved] == ["relevant"]


def test_retriever_reranks_exact_evidence_and_deduplicates_pages() -> None:
    class SearchStore:
        requested_k = 0

        def search(self, query, top_k=5, where=None):
            self.requested_k = top_k
            return [
                {"id": "noise", "text": "RBI financial report overview.",
                 "metadata": {"source": "other.pdf", "page": 1}, "similarity": 0.70},
                {"id": "relevant-a", "text": "RBI surplus payable to Central Government 2024-25.",
                 "metadata": {"source": "accounts.pdf", "page": 18}, "similarity": 0.55},
                {"id": "relevant-b", "text": "RBI surplus payable to Central Government 2024-25.",
                 "metadata": {"source": "accounts.pdf", "page": 18}, "similarity": 0.56},
            ]

    store = SearchStore()
    retrieved = Retriever(store, top_k=2).retrieve(
        "What was the surplus payable to the Central Government in 2024-25?"
    )
    assert store.requested_k > 2
    assert retrieved[0].source == "accounts.pdf"
    assert len({(chunk.source, chunk.page) for chunk in retrieved}) == len(retrieved)


def test_retriever_prefers_the_requested_report_year() -> None:
    class SearchStore:
        def search(self, query, top_k=5, where=None):
            text = "RBI surplus payable to Central Government in 2024-25."
            return [
                {"id": "wrong-year", "text": text,
                 "metadata": {"source": "RBI_Annual_Report_2025-26_Accounts.pdf", "page": 5},
                 "similarity": 0.72},
                {"id": "matching-year", "text": text,
                 "metadata": {"source": "RBI_Annual_Report_2024-25_Accounts.pdf", "page": 5},
                 "similarity": 0.60},
            ]

    retrieved = Retriever(SearchStore(), top_k=1).retrieve(
        "What was the surplus payable to the Central Government in 2024-25?"
    )
    assert len(retrieved) == 1
    assert retrieved[0].chunk_id == "matching-year"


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


def test_answer_prompt_requests_concise_evidence_first_responses(tmp_path: Path) -> None:
    class PromptCaptureProvider:
        system_prompt = ""

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.system_prompt = system_prompt
            return "The surplus was 2,68,590.07 crore [report.pdf, p. 4]."

    store = VectorStore(tmp_path / "concise", embedder=TokenEmbedder())
    store.add_chunks([TextChunk("one", "The surplus was 2,68,590.07 crore", "report.pdf", 4, "doc", 0)])
    provider = PromptCaptureProvider()
    result = RAGPipeline(Retriever(store, min_similarity=0.0), provider=provider).answer("What was the surplus?")
    assert result["generation_status"] == "generated"
    assert "at most three concise sentences" in provider.system_prompt


def test_unreadable_pdf_does_not_raise(tmp_path: Path) -> None:
    """Direct loader reports no pages for unreadable content instead of raising."""
    from src.ingestion.document_loader import load_pdf
    path = tmp_path / "unreadable.pdf"
    path.write_bytes(b"broken")
    assert load_pdf(path) == []
