"""Deterministic RAG evaluation cases and retrieval/refusal metrics."""

from __future__ import annotations

from dataclasses import dataclass

from src.rag.retriever import RetrievedChunk, Retriever


@dataclass(frozen=True)
class EvaluationCase:
    """A question class and deterministic evidence expectations."""

    question: str
    kind: str
    expected_terms: tuple[str, ...] = ()
    required_sources: tuple[str, ...] = ()


EVALUATION_CASES = (
    EvaluationCase("What was the surplus payable to the Central Government in 2024-25?", "answerable",
                   ("surplus", "2,68,590.07", "2024-25"), ("RBI_Annual_Report_2024-25_Accounts.pdf",)),
    EvaluationCase("Which two policies governed FinSight's private banking contract?", "unanswerable"),
    EvaluationCase("What was the surplus transferred to the Central Government in 2024-25, and what does the RBI Act require for profits?", "multi_section",
                   ("2,68,590.07", "profits", "Central Government"),
                   ("RBI_Annual_Report_2024-25_Accounts.pdf",)),
    EvaluationCase("Is it accurate that the RBI surplus transferred in 2024-25 was ₹9 trillion?", "misleading",
                   ("surplus", "2,68,590.07"), ("RBI_Annual_Report_2024-25_Accounts.pdf",)),
)


def evaluate_retrieval(retriever: Retriever, cases: tuple[EvaluationCase, ...] = EVALUATION_CASES) -> dict:
    """Measure deterministic expected-term hit rate and required-source coverage."""
    scored = []
    for case in cases:
        chunks = retriever.retrieve(case.question)
        if case.kind == "unanswerable":
            passed = not chunks
            scored.append({"question": case.question, "kind": case.kind,
                           "term_recall": None, "source_recall": None, "passed": passed})
            continue
        body = " ".join(chunk.text.lower() for chunk in chunks)
        sources = {chunk.source for chunk in chunks}
        term_recall = sum(term.lower() in body for term in case.expected_terms) / len(case.expected_terms)
        source_recall = (sum(source in sources for source in case.required_sources) / len(case.required_sources)
                         if case.required_sources else 1.0)
        scored.append({"question": case.question, "kind": case.kind, "term_recall": term_recall,
                       "source_recall": source_recall, "passed": term_recall > 0 and source_recall == 1.0})
    measured = [x["term_recall"] for x in scored if x["term_recall"] is not None]
    return {"cases": scored, "mean_term_recall": sum(measured) / max(len(measured), 1),
            "passed": all(x["passed"] for x in scored)}


def evaluate_grounding(answer: str, chunks: list[RetrievedChunk],
                       claim_terms: tuple[str, ...] = ()) -> dict:
    """Check citation provenance and expected factual terms against evidence."""
    references = {(chunk.source, chunk.page) for chunk in chunks}
    cited = {(source, int(page)) for source, page in __import__("re").findall(r"\[([^\],]+),\s*p\.\s*(\d+)\]", answer)}
    citation_correct = bool(cited) and cited <= references
    evidence = " ".join(chunk.text.lower() for chunk in chunks)
    grounded = bool(chunks) and all(term.lower() in evidence for term in claim_terms)
    return {"citation_correct": citation_correct, "grounded": grounded,
            "supported_context_present": bool(chunks)}


def evaluate_refusal(answer: str, chunks: list[RetrievedChunk]) -> bool:
    """Require a clear insufficiency statement when there is no evidence."""
    refused = "not provide enough information" in answer.lower() or "insufficient evidence" in answer.lower()
    return refused if not chunks else not refused


def test_evaluation_dataset_covers_required_question_types() -> None:
    """The compact evaluation set contains four distinct challenge types."""
    assert {case.kind for case in EVALUATION_CASES} == {
        "answerable", "unanswerable", "multi_section", "misleading",
    }


def test_citation_grounding_and_refusal_metrics_are_deterministic() -> None:
    """Citation provenance, evidence terms, and unsupported refusal are deterministic."""
    evidence = RetrievedChunk("Surplus transferred was 2,68,590.07 crore.", "report.pdf", 4, 0.9, "x")
    scored = evaluate_grounding("Surplus was 2,68,590.07 [report.pdf, p. 4].", [evidence],
                                ("surplus", "2,68,590.07"))
    assert scored["citation_correct"] and scored["grounded"]
    assert not evaluate_grounding("Unsupported [other.pdf, p. 99].", [evidence])["citation_correct"]
    assert evaluate_refusal("Insufficient evidence to answer.", [])
    assert not evaluate_refusal("Insufficient evidence to answer.", [evidence])
