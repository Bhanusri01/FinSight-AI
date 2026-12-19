"""Overview dashboard backed by read-only aggregates from the existing SQLite file."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import metric_row, page_header
from src.ui.services import load_anomaly_outputs, load_dashboard_data


def _compact(value: object) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "—"
    if abs(amount) >= 1_000_000_000:
        return f"{amount / 1_000_000_000:.2f}B"
    if abs(amount) >= 1_000_000:
        return f"{amount / 1_000_000:.2f}M"
    if abs(amount) >= 10_000:
        return f"{amount / 1_000:.1f}K"
    return f"{amount:,.2f}"


def _navigate_to(page: str) -> None:
    """Select a workspace from an overview quick action."""
    st.session_state["finsight_navigation"] = page


def render_dashboard() -> None:
    """Render live database totals and interactive transaction/payment charts."""
    page_header("Financial overview",
                "A clear snapshot of activity, liquidity, and saved risk signals across your demo ledger.",
                eyebrow="PORTFOLIO OVERVIEW")
    st.markdown(
        '<div class="fs-hero-strip">'
        '<div><strong>Your financial command center</strong><br>'
        '<span>Explore the synthetic ledger, search RBI research, and review model signals.</span></div>'
        '<div class="fs-status-top"><span class="fs-status-dot"></span>'
        '<span>LOCAL DATA · READ-ONLY</span></div></div>',
        unsafe_allow_html=True,
    )
    action_left, action_right, _spacer = st.columns([1, 1, 2])
    with action_left:
        st.button("✦  Ask the research assistant", type="primary", use_container_width=True,
                  on_click=_navigate_to, args=("AI Research Assistant",), key="overview_open_assistant")
    with action_right:
        st.button("▤  Search RBI documents", use_container_width=True,
                  on_click=_navigate_to, args=("Document Research",), key="overview_open_documents")
    try:
        with st.spinner("Reading financial ledger…"):
            data = load_dashboard_data()
    except Exception as exc:
        st.error(f"The local financial database could not be read ({type(exc).__name__}).")
        st.info("Confirm that data/finsight.db exists and is readable, then refresh this page.")
        return

    counts = data["counts"]
    cash: pd.DataFrame = data["cash"]
    if cash.empty:
        cash_value, cash_month = "—", "No monthly balances recorded"
    else:
        latest = cash.iloc[-1]
        cash_value = _compact(latest["closing_balance"])
        cash_month = f"Recorded {str(latest['month'])[:7]}"

    try:
        predictions, _metadata = load_anomaly_outputs()
        flagged = int(predictions["predicted_anomaly"].astype(bool).sum()) if "predicted_anomaly" in predictions else 0
        scored = len(predictions)
    except Exception:
        flagged, scored = 0, 0
    anomaly_delta = f"{flagged / scored:.1%} flagged" if scored else "Saved scores unavailable"

    metric_row([
        ("Transactions", f"{int(counts['transaction_count']):,}", None),
        ("Payment volume", _compact(counts["payment_amount"]), None),
        ("Vendors", f"{int(counts['vendor_count']):,}", None),
        ("Closing cash", cash_value, None),
    ])
    st.caption(f"All amounts use synthetic dataset units · latest cash balance: {cash_month}")

    left, right = st.columns([1.55, 1])
    with left:
        st.subheader("Monthly liquidity")
        if cash.empty:
            st.info("No cash-balance history is available.")
        else:
            view = cash.copy()
            view["month"] = view["month"].astype(str).str[:7]
            st.line_chart(view.set_index("month")[["total_inflows", "total_outflows"]],
                          color=["#36c9ae", "#f59e73"], height=300)
            st.caption("Monthly totals from the cash_balances table. Values are shown in dataset units.")
            st.area_chart(view.set_index("month")[["closing_balance"]], color="#6896ff", height=190)
    with right:
        st.subheader("Transaction mix")
        transactions: pd.DataFrame = data["transactions"]
        if transactions.empty:
            st.info("No completed transaction totals are available.")
        else:
            currencies = sorted(transactions["currency"].dropna().unique().tolist())
            selected_currency = st.selectbox("Currency", currencies, key="overview_currency")
            filtered = transactions.loc[transactions.currency == selected_currency]
            st.bar_chart(filtered.set_index("transaction_type")[["record_count"]],
                         color="#36c9ae", height=240)
            st.caption(f"Completed transactions · {selected_currency}; amounts across currencies are kept separate.")
        statuses: pd.DataFrame = data["statuses"]
        if not statuses.empty:
            st.markdown("**Transaction status**")
            st.bar_chart(statuses.set_index("status")[["record_count"]], color="#6896ff", height=190)

    st.divider()
    payment_col, anomaly_col = st.columns([1.55, 1])
    with payment_col:
        st.subheader("Invoice payment trend")
        trend: pd.DataFrame = data["payment_trend"]
        if trend.empty:
            st.info("No payment history is available.")
        else:
            pivot = trend.pivot(index="month", columns="payment_status", values="amount_total").fillna(0)
            st.area_chart(pivot, height=290)
            st.caption("Invoice-date totals by payment status; amounts use the dataset's units.")
    with anomaly_col:
        st.subheader("Potential anomaly signals")
        if scored:
            metric_row([
                ("Flagged", f"{flagged:,}", anomaly_delta),
                ("Scored", f"{scored:,}", None),
            ])
            st.caption("Isolation Forest flags indicate unusual patterns, not confirmed fraud.")
        else:
            st.info("Saved anomaly predictions are not available. This page will not retrain the model.")
    st.caption("Financial figures are read from the local synthetic SQLite database and existing prediction output.")
