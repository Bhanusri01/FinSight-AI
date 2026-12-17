"""Shared visual theme for the FinSight Streamlit dashboard."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    """Apply a responsive, restrained financial research interface theme."""
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; --fs-ink: #edf4fb; --fs-muted: #9aabc0;
               --fs-line: rgba(148, 163, 184, .16); --fs-panel: #0e1a29;
               --fs-accent: #36c9ae; }
        html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
        .stApp {
            background:
              radial-gradient(ellipse at 16% -8%, rgba(23, 89, 111, .22), transparent 44%),
              radial-gradient(ellipse at 100% 0%, rgba(47, 87, 141, .10), transparent 32%),
              #08111f;
            color: var(--fs-ink);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1928 0%, #091321 100%);
            border-right: 1px solid var(--fs-line);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #9aabc0; }
        .block-container { padding: 2.1rem clamp(1.1rem, 3vw, 3rem) 3.25rem;
                           max-width: 1540px; }
        h1, h2, h3 { color: #f3f7fb; letter-spacing: -.03em; }
        h1 { font-size: clamp(2rem, 3.6vw, 2.8rem) !important; line-height: 1.08 !important;
             margin: .25rem 0 .5rem !important; }
        h2 { font-size: clamp(1.3rem, 2vw, 1.65rem) !important; margin-top: 1.55rem !important; }
        h3 { font-size: 1.08rem !important; }
        [data-testid="stCaptionContainer"] { color: var(--fs-muted); }
        .fs-brand { display: flex; align-items: center; gap: .7rem; margin: .15rem 0 .3rem; }
        .fs-brand-mark { display: grid; place-items: center; width: 2.2rem; height: 2.2rem;
                         border: 1px solid rgba(54, 201, 174, .5); border-radius: .7rem;
                         background: rgba(54, 201, 174, .12); color: var(--fs-accent);
                         font-size: .8rem; font-weight: 800; letter-spacing: .04em; }
        .fs-brand-name { color: #f3f7fb; font-size: 1.08rem; font-weight: 750; letter-spacing: -.02em; }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(18, 34, 52, .96), rgba(12, 25, 41, .96));
            border: 1px solid var(--fs-line); box-shadow: 0 8px 24px rgba(0, 0, 0, .12);
            padding: 1rem 1.1rem; border-radius: 14px; min-height: 112px;
        }
        [data-testid="stMetricLabel"] { color: #9aabc0; }
        [data-testid="stMetricValue"] { color: #f3f7fb; font-size: clamp(1.35rem, 2.2vw, 1.8rem); }
        div[data-testid="stAlert"] { border-radius: 12px; border: 1px solid var(--fs-line); }
        div[data-testid="stDataFrame"] { border: 1px solid var(--fs-line); border-radius: 12px; }
        [data-testid="stForm"] { border: 1px solid var(--fs-line); border-radius: 14px;
                                  background: rgba(14, 26, 41, .56); padding: 1.15rem; }
        [data-testid="stExpander"] { border: 1px solid var(--fs-line); border-radius: 12px;
                                      background: rgba(14, 26, 41, .42); }
        [data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; }
        [data-testid="stSidebar"] [role="radio"] { border-radius: 9px; padding: .28rem .5rem; }
        [data-testid="stSidebar"] [role="radio"][aria-checked="true"] {
            background: rgba(54, 201, 174, .12); color: #eafffa; }
        .fs-eyebrow { color: var(--fs-accent); font-size: .7rem; letter-spacing: .17em;
                      text-transform: uppercase; font-weight: 750; }
        .fs-heading-rule { height: 1px; margin: .9rem 0 1.5rem;
                           background: linear-gradient(90deg, rgba(54, 201, 174, .48), var(--fs-line) 42%, transparent); }
        .fs-card {
            background: linear-gradient(145deg, rgba(18, 34, 52, .92), rgba(12, 25, 41, .92));
            border: 1px solid var(--fs-line); border-radius: 14px;
            padding: 1rem 1.15rem; margin: .2rem 0 1rem;
        }
        .fs-status { color: var(--fs-accent); font-weight: 650; }
        button[kind="primary"] { background: #138d7d; border-color: #29bda5; }
        button[kind="primary"]:hover { background: #17a18d; border-color: #58dbc2; }
        [data-testid="stSidebar"] [data-testid="stButton"] button { width: 100%; }
        @media (max-width: 720px) {
            .block-container { padding: 1.25rem .9rem 2rem; }
            [data-testid="stMetric"] { min-height: 96px; padding: .8rem; }
            [data-testid="stMetricValue"] { font-size: 1.35rem; }
            [data-testid="stForm"] { padding: .85rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
