"""Deterministic RAG retrieval and citation evaluation on manually checked pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.rag.retriever import RetrievedChunk, Retriever
from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline

REPORT = "RBI_Annual_Report_2024-25_Accounts.pdf"


@dataclass(frozen=True)
class RAGEvaluationCase:
    """Evaluation question with relevance labels checked against extracted report pages."""

    question: str
    kind: str
    relevant_pages: tuple[int, ...]


# Page labels refer to physical PDF pages; facts and labels were checked against
# the local PDF text: pp. 1 (balance-sheet change) and 5 (income statement/surplus).
RAG_CASES: tuple[RAGEvaluationCase, ...] = (
    RAGEvaluationCase("What was the surplus payable to the Central Government in 2024-25?",
                      "answerable", (5,)),
    RAGEvaluationCase("What was total expenditure in the RBI income statement for 2024-25?",
                      "answerable", (5,)),
    RAGEvaluationCase("How much did the RBI balance sheet increase in 2024-25?",
                      "answerable", (1,)),
    RAGEvaluationCase("What was the RBI balance sheet increase and the surplus payable to government?",
                      "multi_section", (1, 5)),
    RAGEvaluationCase("What was FinSight vendor V-0001's overdue invoice total in 2026?",
                      "unanswerable", ()),
    RAGEvaluationCase("Was the RBI surplus payable in 2024-25 ₹9 trillion?",
                      "misleading", (5,)),
)


def precision_at_k(retrieved: Sequence[RetrievedChunk], relevant_pages: set[int], k: int,
                   source: str = REPORT) -> float:
    """Return hits among top-k divided by k (missing results count as misses)."""
    if k < 1:
        raise ValueError("k must be positive")
    top = list(retrieved[:k])
    hits = sum(chunk.source == source and chunk.page in relevant_pages for chunk in top)
    return hits / k


def recall_at_k(retrieved: Sequence[RetrievedChunk], relevant_pages: set[int], k: int,
                source: str = REPORT) -> float | None:
    """Return fraction of labeled relevant report pages found in top-k."""
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant_pages:
        return None
    found = {chunk.page for chunk in retrieved[:k] if chunk.source == source}
    return len(found & relevant_pages) / len(relevant_pages)


def reciprocal_rank(retrieved: Sequence[RetrievedChunk], relevant_pages: set[int],
                    source: str = REPORT) -> float | None:
    """Return reciprocal rank of the first relevant retrieved passage."""
    if not relevant_pages:
        return None
    for rank, chunk in enumerate(retrieved, 1):
        if chunk.source == source and chunk.page in relevant_pages:
            return 1.0 / rank
    return 0.0


def evaluate_citations(citations: Sequence[dict[str, Any]],
                       chunks: Sequence[RetrievedChunk], case: RAGEvaluationCase) -> dict[str, Any]:
    """Score document and page provenance against retrieved and manually labeled evidence."""
    retrieved_refs = {(chunk.source, chunk.page) for chunk in chunks}
    citations_refs = {(str(item.get("source")), int(item.get("page", -1))) for item in citations}
    expected_refs = {(REPORT, page) for page in case.relevant_pages}
    return {
        "source_document_correct": bool(citations_refs) and all(source == REPORT for source, _ in citations_refs),
        "citation_matches_retrieved_chunk": bool(citations_refs) and citations_refs <= retrieved_refs,
        "page_citation_correct": bool(citations_refs & expected_refs) if expected_refs else not citations_refs,
    }


def evaluate_abstention(answer: str, chunks: Sequence[RetrievedChunk], *,
                        evidence_expected: bool) -> bool:
    """Check abstention for no-context cases and non-abstention when context exists."""
    refused = INSUFFICIENT_EVIDENCE.lower() in answer.lower() or "insufficient evidence" in answer.lower()
    if not evidence_expected:
        return refused and not chunks
    return bool(chunks) and not refused


def evaluate_rag(retriever: Retriever, *, cases: Sequence[RAGEvaluationCase] = RAG_CASES,
                 k: int = 5) -> dict[str, Any]:
    """Run actual retrieval and calculate deterministic ranked-retrieval metrics."""
    details: list[dict[str, Any]] = []
    for case in cases:
        chunks = retriever.retrieve(case.question)
        expected = set(case.relevant_pages)
        relevant = [chunk for chunk in chunks if chunk.source == REPORT and chunk.page in expected]
        details.append({
            "question": case.question,
            "kind": case.kind,
            "relevant_pages": list(case.relevant_pages),
            "retrieved_pages": [{"source": c.source, "page": c.page,
                                 "similarity": round(c.similarity, 6)} for c in chunks[:k]],
            "precision_at_k": precision_at_k(chunks, expected, k),
            "recall_at_k": recall_at_k(chunks, expected, k),
            "reciprocal_rank": reciprocal_rank(chunks[:k], expected),
            "source_document_correct": bool(chunks) and all(c.source == REPORT for c in chunks[:k]),
            "page_citation_correct": bool(relevant),
            "relevant_chunk_retrieved": bool(relevant),
            "unanswerable_retrieval_empty": not chunks if not expected else None,
        })
    answerable = [case for case in details if case["recall_at_k"] is not None]
    unanswerable = [case for case in details if case["recall_at_k"] is None]
    return {
        "method": "live existing Retriever; relevance labeled by physical PDF page",
        "k": k,
        "case_count": len(details),
        "answerable_case_count": len(answerable),
        "unanswerable_case_count": len(unanswerable),
        "mean_precision_at_k": _mean([case["precision_at_k"] for case in answerable]),
        "mean_recall_at_k": _mean([case["recall_at_k"] for case in answerable]),
        "mean_reciprocal_rank": _mean([case["reciprocal_rank"] for case in answerable]),
        "source_document_accuracy": _mean([float(case["source_document_correct"]) for case in answerable]),
        "page_citation_correctness_rate": _mean([float(case["page_citation_correct"]) for case in answerable]),
        "unanswerable_empty_retrieval_rate": _mean([float(case["unanswerable_retrieval_empty"]) for case in unanswerable]),
        "cases": details,
        "answer_generation_evaluated": False,
        "generated_citation_evaluated": False,
        "no_context_abstention": deterministic_abstention_smoke_test(),
        "limitation": "Retrieval metrics do not establish answer correctness; no LLM judge was used.",
    }


def _mean(values: Sequence[float | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    return sum(numeric) / len(numeric) if numeric else None


def deterministic_abstention_smoke_test() -> dict[str, Any]:
    """Exercise the existing RAG no-context branch without making an API call."""

    class EmptyRetriever:
        def retrieve(self, question: str, metadata_filter: dict | None = None) -> list:
            return []

    result = RAGPipeline(EmptyRetriever()).answer("Unanswerable question")  # type: ignore[arg-type]
    return {"passed": evaluate_abstention(result["answer"], result["chunks"], evidence_expected=False),
            "answer_generation_evaluated": False}
