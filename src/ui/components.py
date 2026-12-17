"""Small reusable Streamlit presentation helpers."""

from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st


def page_header(title: str, subtitle: str, eyebrow: str = "FINSIGHT AI") -> None:
    """Render a consistent page heading."""
    st.markdown(f'<div class="fs-eyebrow">{escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)
    st.markdown('<div class="fs-heading-rule"></div>', unsafe_allow_html=True)


def metric_row(items: list[tuple[str, Any, str | None]]) -> None:
    """Render a responsive row of value, label and optional delta metrics."""
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        with column:
            st.metric(label, value, delta)


def status_badge(label: str, status: str) -> None:
    """Show an execution status using its recorded value."""
    lowered = status.lower()
    if lowered in {"succeeded", "completed", "passed"}:
        st.success(f"{label}: {status}")
    elif lowered in {"failed", "partial", "error"}:
        st.warning(f"{label}: {status}")
    else:
        st.info(f"{label}: {status}")
