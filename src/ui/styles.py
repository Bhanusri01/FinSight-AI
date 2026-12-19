"""Shared visual theme for the FinSight Streamlit dashboard."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    """Apply the shared responsive visual system for the FinSight workspace."""
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --fs-bg: #07111f;
            --fs-panel: #0d1b2b;
            --fs-panel-raised: #122338;
            --fs-line: rgba(155, 181, 207, .14);
            --fs-line-strong: rgba(155, 181, 207, .24);
            --fs-ink: #edf5fb;
            --fs-muted: #92a6ba;
            --fs-accent: #39d6b3;
            --fs-blue: #83aaff;
        }
        html, body, [class*="css"] {
            font-family: Inter, "Segoe UI", sans-serif;
        }
        .stApp {
            color: var(--fs-ink);
            background:
                radial-gradient(ellipse at 8% 0%, rgba(21, 94, 103, .20), transparent 35%),
                radial-gradient(ellipse at 92% 4%, rgba(49, 80, 139, .14), transparent 30%),
                var(--fs-bg);
        }
        [data-testid="stHeader"] {
            background: rgba(7, 17, 31, .75);
            border-bottom: 1px solid rgba(155, 181, 207, .06);
        }
        [data-testid="stToolbar"] { right: 1rem; }
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            max-width: 1480px;
            padding: 2.1rem clamp(1.2rem, 3.4vw, 3.5rem) 4rem;
        }
        h1, h2, h3 {
            color: var(--fs-ink);
            letter-spacing: -.035em;
        }
        h1 {
            font-size: clamp(2.15rem, 3.7vw, 3rem) !important;
            line-height: 1.04 !important;
            margin: .3rem 0 .55rem !important;
            font-weight: 720 !important;
        }
        h2 {
            font-size: clamp(1.25rem, 2vw, 1.55rem) !important;
            margin-top: 1.8rem !important;
            font-weight: 650 !important;
        }
        h3 {
            font-size: 1.04rem !important;
            font-weight: 650 !important;
        }
        p, [data-testid="stCaptionContainer"] {
            color: var(--fs-muted);
        }
        a { color: var(--fs-accent) !important; }
        [data-testid="stSidebar"] {
            min-width: 264px;
            max-width: 264px;
            background: linear-gradient(180deg, #091625 0%, #081321 100%);
            border-right: 1px solid var(--fs-line);
        }
        [data-testid="stSidebar"] > div:first-child {
            padding: 1.35rem 1rem 1.2rem;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: var(--fs-muted);
        }
        .fs-brand {
            display: flex;
            align-items: center;
            gap: .75rem;
            margin: .1rem 0 .15rem;
        }
        .fs-brand-mark {
            display: grid;
            place-items: center;
            width: 2.45rem;
            height: 2.45rem;
            border: 1px solid rgba(57, 214, 179, .4);
            border-radius: .8rem;
            background: linear-gradient(145deg, rgba(57, 214, 179, .18), rgba(57, 214, 179, .04));
            color: var(--fs-accent);
            font-size: 1.2rem;
            font-weight: 800;
        }
        .fs-brand-name {
            color: var(--fs-ink);
            font-size: 1.16rem;
            font-weight: 760;
            letter-spacing: -.035em;
        }
        .fs-sidebar-subtitle {
            color: #7f95aa;
            font-size: .76rem;
            margin: .45rem 0 1.8rem 3.2rem;
        }
        .fs-nav-label {
            color: #6d849a;
            font-size: .66rem;
            font-weight: 750;
            letter-spacing: .16em;
            margin: 0 0 .65rem .45rem;
        }
        [data-testid="stSidebar"] [role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: .22rem;
        }
        [data-testid="stSidebar"] [role="radio"] {
            min-height: 2.55rem;
            padding: .45rem .68rem;
            border: 1px solid transparent;
            border-radius: 11px;
            color: #a7b8c8;
            transition: background .15s ease, border-color .15s ease, color .15s ease;
        }
        [data-testid="stSidebar"] [role="radio"]:hover {
            background: rgba(255, 255, 255, .035);
            color: var(--fs-ink);
        }
        [data-testid="stSidebar"] [role="radio"][aria-checked="true"] {
            color: #eafff8;
            background: linear-gradient(90deg, rgba(57, 214, 179, .15), rgba(57, 214, 179, .055));
            border-color: rgba(57, 214, 179, .19);
        }
        [data-testid="stSidebar"] input[type="radio"] { accent-color: var(--fs-accent); }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] hr {
            border-color: var(--fs-line);
            margin: 1.2rem 0;
        }
        .fs-status-card {
            padding: .95rem 1rem;
            margin: .8rem 0 .75rem;
            border: 1px solid var(--fs-line);
            border-radius: 13px;
            background: rgba(17, 34, 52, .72);
        }
        .fs-status-card.is-ready { border-color: rgba(57, 214, 179, .26); }
        .fs-status-top {
            display: flex;
            align-items: center;
            gap: .45rem;
            color: #a6bacb;
            font-size: .62rem;
            font-weight: 750;
            letter-spacing: .12em;
        }
        .fs-status-dot {
            width: .43rem;
            height: .43rem;
            border-radius: 50%;
            background: var(--fs-accent);
            box-shadow: 0 0 12px rgba(57, 214, 179, .45);
        }
        .fs-status-card strong {
            display: block;
            color: var(--fs-ink);
            font-size: .85rem;
            margin-top: .55rem;
        }
        .fs-status-card p {
            color: #8299ad !important;
            font-size: .7rem;
            line-height: 1.45;
            margin: .3rem 0 0 !important;
        }
        .fs-data-note {
            display: flex;
            flex-direction: column;
            gap: .2rem;
            padding: .45rem .25rem;
        }
        .fs-data-note span {
            color: #6d849a;
            font-size: .61rem;
            font-weight: 750;
            letter-spacing: .13em;
        }
        .fs-data-note strong {
            color: #b7c8d6;
            font-size: .76rem;
            font-weight: 600;
        }
        .fs-eyebrow {
            color: var(--fs-accent);
            font-size: .68rem;
            letter-spacing: .17em;
            text-transform: uppercase;
            font-weight: 760;
        }
        .fs-heading-rule {
            height: 1px;
            margin: 1rem 0 1.65rem;
            background: linear-gradient(90deg, rgba(57, 214, 179, .42), var(--fs-line) 45%, transparent);
        }
        [data-testid="stMetric"] {
            min-height: 112px;
            padding: 1.05rem 1.1rem;
            border: 1px solid var(--fs-line);
            border-radius: 15px;
            background: linear-gradient(145deg, rgba(18, 35, 54, .96), rgba(12, 26, 42, .94));
            box-shadow: 0 12px 30px rgba(0, 0, 0, .12);
        }
        [data-testid="stMetricLabel"] {
            color: #91a6ba;
            font-size: .76rem;
            line-height: 1.25;
            white-space: normal;
        }
        [data-testid="stMetricValue"] {
            color: #f1f7fb;
            font-size: clamp(1.35rem, 2vw, 1.8rem);
            font-weight: 700;
        }
        [data-testid="stMetricDelta"] { font-size: .7rem; }
        div[data-testid="stAlert"] {
            border-radius: 13px;
            border: 1px solid var(--fs-line);
            background: rgba(17, 34, 52, .72);
        }
        div[data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid var(--fs-line);
            border-radius: 13px;
            background: rgba(13, 27, 43, .8);
        }
        [data-testid="stForm"] {
            padding: 1.25rem;
            border: 1px solid var(--fs-line);
            border-radius: 15px;
            background: linear-gradient(145deg, rgba(15, 30, 47, .9), rgba(11, 24, 39, .82));
        }
        [data-testid="stExpander"] {
            border: 1px solid var(--fs-line);
            border-radius: 13px;
            background: rgba(13, 27, 43, .52);
        }
        [data-testid="stChatMessage"] {
            border: 1px solid var(--fs-line);
            border-radius: 16px;
            background: rgba(14, 29, 46, .74);
        }
        [data-testid="stChatInput"] {
            border-color: var(--fs-line-strong);
            border-radius: 15px;
            background: rgba(12, 26, 42, .95);
        }
        input, textarea, [data-baseweb="select"] > div {
            border-color: var(--fs-line-strong) !important;
        }
        button[kind="primary"], [data-testid="stBaseButton-primary"] {
            color: #06221d;
            background: linear-gradient(135deg, #43d9b7, #24b99d);
            border: 1px solid #45d7b6;
            font-weight: 700;
        }
        button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
            color: #041a17;
            background: #62e5c7;
            border-color: #62e5c7;
        }
        [data-testid="stBaseButton-primary"] p { color: #06221d !important; }
        [data-testid="stButton"] button {
            min-height: 2.55rem;
            border-radius: 10px;
            transition: transform .12s ease, border-color .12s ease, background .12s ease;
        }
        [data-testid="stButton"] button:hover {
            border-color: rgba(57, 214, 179, .45);
            transform: translateY(-1px);
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button { width: 100%; }
        .fs-hero-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1rem 1.15rem;
            margin: -.25rem 0 1.25rem;
            border: 1px solid rgba(57, 214, 179, .18);
            border-radius: 14px;
            background: linear-gradient(105deg, rgba(20, 70, 72, .43), rgba(17, 35, 54, .56));
        }
        .fs-hero-strip strong { color: var(--fs-ink); font-size: .88rem; }
        .fs-hero-strip span { color: #9db4c4; font-size: .76rem; }
        .fs-hero-strip .fs-status-dot { flex: 0 0 auto; }
        .fs-section-note {
            color: var(--fs-muted);
            font-size: .78rem;
            margin-top: -.5rem;
        }
        .fs-prompt-card {
            min-height: 7rem;
            padding: 1rem 1.05rem;
            border: 1px solid var(--fs-line);
            border-radius: 14px;
            background: linear-gradient(145deg, rgba(17, 35, 54, .92), rgba(12, 26, 42, .9));
        }
        .fs-prompt-card strong {
            display: block;
            color: #e8f2f8;
            font-size: .84rem;
            margin-bottom: .35rem;
        }
        .fs-prompt-card span {
            color: #8fa5b9;
            font-size: .73rem;
            line-height: 1.45;
        }
        @media (max-width: 900px) {
            [data-testid="stSidebar"] { min-width: 235px; max-width: 235px; }
            .block-container { padding-left: 1.25rem; padding-right: 1.25rem; }
        }
        @media (max-width: 640px) {
            .block-container { padding: 1.35rem .85rem 2.5rem; }
            [data-testid="stMetric"] { min-height: 92px; padding: .8rem; }
            [data-testid="stMetricValue"] { font-size: 1.28rem; }
            [data-testid="stForm"] { padding: .85rem; }
            .fs-hero-strip { align-items: flex-start; flex-direction: column; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
