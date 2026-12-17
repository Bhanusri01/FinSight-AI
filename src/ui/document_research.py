"""Document retrieval page using the existing persisted RAG components."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass

import pandas as pd
import streamlit as st

from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline
from src.ui.components import page_header
from src.ui.services import get_retriever, llm_is_configured, llm_status


def render_document_research() -> None:
    """Offer document retrieval and optional grounded generation without reindexing."""
    page_header("Document research", "Search the indexed public financial reports and inspect source passages.")
    has_key = llm_is_configured()
    if has_key:
        status = llm_status()
        st.caption(f"Grounded generation: {status['provider']} · {status['model']} · timeout {status['timeout_seconds']}s")
    else:
        st.info("Retrieval-only mode: source passages and relevance scores are available; generated answers need the selected provider's API key.")

    with st.form("document_research_form"):
        question = st.text_input("Research question", placeholder="What does the RBI annual report say about expenditure?")
        submitted = st.form_submit_button("Search documents", type="primary")
    if not submitted:
        st.caption("The document index is read-only here. Opening this page does not re-index PDFs.")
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

        st.subheader(f"Retrieved passages · {len(chunks)}")
        if chunks:
            rows = []
            for chunk in chunks:
                item = asdict(chunk) if is_dataclass(chunk) else chunk
                rows.append({"Source": item.get("source"), "Page": item.get("page"),
                             "Similarity": item.get("similarity"), "Text": item.get("text")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                         column_config={"Similarity": st.column_config.ProgressColumn(
                             "Similarity", min_value=0.0, max_value=1.0, format="%.3f")})
            for index, chunk in enumerate(chunks, 1):
                item = asdict(chunk) if is_dataclass(chunk) else chunk
                st.markdown(f"**{index}. {item.get('source')} · page {item.get('page')}**")
                st.write(item.get("text", ""))
        elif answer == INSUFFICIENT_EVIDENCE or not chunks:
            st.caption("No relevant passages were returned by the current retrieval threshold.")
    except Exception as exc:
        st.error(f"Document retrieval failed ({type(exc).__name__}). The stored index was not modified.")
