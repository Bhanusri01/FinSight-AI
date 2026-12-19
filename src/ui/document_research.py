"""Document retrieval page using the existing persisted RAG components."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from html import escape

import streamlit as st

from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline
from src.ui.components import metric_row, page_header
from src.ui.services import get_retriever, llm_is_configured, llm_status


def render_document_research() -> None:
    """Offer document retrieval and optional grounded generation without reindexing."""
    page_header("Document research",
                "Search RBI reports, inspect the matching passages, and follow every answer back to its page.",
                eyebrow="RESEARCH LIBRARY")
    has_key = llm_is_configured()
    if has_key:
        status = llm_status()
        status_text = (f"Grounded generation ready · {status['provider']} · "
                       f"{status['model']} · {status['timeout_seconds']} sec timeout")
        status_label = "MODEL CONNECTED"
    else:
        status_text = "Source passages and relevance scores are available; generated answers need a provider key."
        status_label = "RETRIEVAL-ONLY MODE"
    st.markdown(
        f'<div class="fs-hero-strip"><div><strong>{status_label}</strong><br>'
        f'<span>{escape(status_text)}</span></div><div class="fs-status-top">'
        '<span class="fs-status-dot"></span><span>PAGE-LEVEL SOURCES</span></div></div>',
        unsafe_allow_html=True,
    )

    with st.form("document_research_form"):
        question = st.text_input("What would you like to research?",
                                 placeholder="e.g. How did RBI's balance sheet change in 2025-26?")
        submitted = st.form_submit_button("Search the RBI library", type="primary")
    if not submitted:
        st.caption("The indexed documents are read-only here; searching never triggers re-indexing.")
        return
    if not question.strip():
        st.warning("Enter a question to search the indexed documents.")
        return

    try:
        retriever = get_retriever()
        answer = None
        chunks = []
        generation_warning = None
        if has_key:
            try:
                with st.spinner("Retrieving evidence and checking a grounded answer…"):
                    result = RAGPipeline(retriever).answer(question.strip())
                answer, chunks = result["answer"], result["chunks"]
                if result.get("generation_metrics"):
                    metrics = result["generation_metrics"]
                    st.caption(f"Generation: {metrics.get('latency_ms', 'n/a')} ms · {metrics.get('total_tokens', 'n/a')} tokens")
                if result.get("generation_status") == "unavailable":
                    generation_warning = result.get("generation_error", "Answer generation was unavailable.")
            except Exception as exc:
                generation_warning = f"Answer generation was unavailable ({type(exc).__name__}); showing retrieval evidence only."
                with st.spinner("Searching the local document index…"):
                    chunks = retriever.retrieve(question.strip())
        else:
            with st.spinner("Searching the local document index…"):
                chunks = retriever.retrieve(question.strip())

        if generation_warning:
            st.warning(generation_warning)
        if answer is not None:
            st.subheader("Grounded answer")
            if answer == INSUFFICIENT_EVIDENCE:
                st.info(answer)
            else:
                st.markdown(answer)
        elif chunks:
            st.info("Retrieved evidence is shown below. No AI-generated answer was produced in retrieval-only mode.")
        else:
            st.info(INSUFFICIENT_EVIDENCE)

        if chunks:
            evidence = [asdict(chunk) if is_dataclass(chunk) else chunk for chunk in chunks]
            source_count = len({str(item.get("source")) for item in evidence})
            top_score = max(float(item.get("similarity") or 0) for item in evidence)
            st.subheader("Evidence retrieved")
            metric_row([
                ("Passages", len(evidence), None),
                ("Source documents", source_count, None),
                ("Top match", f"{top_score:.3f}", None),
            ])
            for index, chunk in enumerate(chunks, 1):
                item = asdict(chunk) if is_dataclass(chunk) else chunk
                source = str(item.get("source", "Unknown source"))
                page = item.get("page", "?")
                score = float(item.get("similarity") or 0)
                with st.expander(f"{index:02}. {source} · page {page} · match {score:.3f}",
                                 expanded=index == 1):
                    st.markdown(
                        f'<div class="fs-eyebrow">{escape(source)} · PAGE {escape(str(page))}</div>',
                        unsafe_allow_html=True,
                    )
                    st.write(item.get("text", ""))
        elif answer == INSUFFICIENT_EVIDENCE or not chunks:
            st.caption("No relevant passages were returned by the current retrieval threshold.")
    except Exception as exc:
        st.error(f"Document retrieval failed ({type(exc).__name__}). The stored index was not modified.")
