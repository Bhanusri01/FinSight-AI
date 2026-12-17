"""Read-only anomaly dashboard over saved Isolation Forest predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.ui.components import metric_row, page_header
from src.ui.services import load_anomaly_outputs
from src.ml.anomaly_explainer import anomaly_feature_evidence


def render_anomaly_dashboard() -> None:
    """Filter and visualize saved anomaly predictions without loading or fitting a model."""
    page_header("Anomaly detection", "Inspect saved Isolation Forest scores and filter potential anomalies.")
    try:
        predictions, metadata = load_anomaly_outputs()
    except Exception as exc:
        st.error(f"Saved anomaly outputs could not be read ({type(exc).__name__}).")
        return
    required = {"predicted_anomaly", "anomaly_score", "amount", "vendor_id", "transaction_id"}
    if predictions.empty or not required.issubset(predictions.columns):
        st.info("Saved prediction output is missing or incomplete. This dashboard will not retrain or rescore the model.")
        st.caption("Generate predictions separately with the existing anomaly pipeline, then refresh this page.")
        return

    flagged_total = int(predictions.predicted_anomaly.astype(bool).sum())
    total = len(predictions)
    rate = flagged_total / total if total else 0.0
    conf = metadata or {}
    metric_row([
        ("Transactions scored", f"{total:,}", None),
        ("Potential anomalies", f"{flagged_total:,}", f"{rate:.2%} of scored rows"),
        ("Model", str(conf.get("model_version", "Saved output")), str(conf.get("algorithm", "")) or None),
    ])
    st.warning("A flagged transaction is a potential anomaly, not confirmed fraud.")

    filtered = predictions.copy()
    with st.expander("Filters", expanded=True):
        vendor_values = sorted(filtered.vendor_id.dropna().astype(str).unique().tolist())
        selected_vendors = st.multiselect("Vendor", vendor_values, default=vendor_values, key="anomaly_vendors")
        if selected_vendors:
            filtered = filtered.loc[filtered.vendor_id.astype(str).isin(selected_vendors)]
        elif vendor_values:
            filtered = filtered.iloc[0:0]

        amount_min = float(pd.to_numeric(predictions.amount, errors="coerce").min())
        amount_max = float(pd.to_numeric(predictions.amount, errors="coerce").max())
        low, high = st.slider("Transaction amount", min_value=amount_min, max_value=amount_max,
                              value=(amount_min, amount_max), key="anomaly_amount_range")
        amounts = pd.to_numeric(filtered.amount, errors="coerce")
        filtered = filtered.loc[amounts.between(low, high)]

        status_filter = st.selectbox("Anomaly status", ["All", "Potential anomaly", "Not flagged"],
                                     key="anomaly_status")
        if status_filter == "Potential anomaly":
            filtered = filtered.loc[filtered.predicted_anomaly.astype(bool)]
        elif status_filter == "Not flagged":
            filtered = filtered.loc[~filtered.predicted_anomaly.astype(bool)]

        date_col = "transaction_date"
        if date_col in filtered and filtered[date_col].notna().any():
            dates = filtered[date_col].dropna()
            date_start, date_end = dates.min().date(), dates.max().date()
            date_value = st.date_input("Transaction date range", value=(date_start, date_end),
                                       min_value=date_start, max_value=date_end, key="anomaly_dates")
            if isinstance(date_value, tuple) and len(date_value) == 2:
                date_series = pd.to_datetime(filtered[date_col], errors="coerce").dt.date
                filtered = filtered.loc[date_series.between(date_value[0], date_value[1])]

    st.caption(f"Showing {len(filtered):,} of {total:,} scored records after filters.")
    chart_col, vendor_col = st.columns(2)
    with chart_col:
        st.subheader("Anomaly score distribution")
        scores = pd.to_numeric(filtered.anomaly_score, errors="coerce").dropna().to_numpy()
        if scores.size:
            counts, edges = np.histogram(scores, bins=min(20, max(5, int(np.sqrt(scores.size)))))
            histogram = pd.DataFrame({"Score range": [f"{edges[i]:.3f}–{edges[i + 1]:.3f}" for i in range(len(counts))],
                                      "Records": counts})
            st.bar_chart(histogram.set_index("Score range"), color="#6896ff", height=290)
        else:
            st.info("No score values match the selected filters.")
    with vendor_col:
        st.subheader("Potential anomalies by vendor")
        flagged = filtered.loc[filtered.predicted_anomaly.astype(bool)]
        if flagged.empty:
            st.info("No flagged records match the selected filters.")
        else:
            counts = (flagged.groupby("vendor_id").size().sort_values(ascending=False)
                      .head(12).rename("Flagged transactions"))
            st.bar_chart(counts, color="#f59e73", height=290)

    st.subheader("Transaction amount distribution")
    amount_data = filtered[["amount", "predicted_anomaly"]].copy()
    amount_data["amount"] = pd.to_numeric(amount_data.amount, errors="coerce")
    amount_data = amount_data.dropna(subset=["amount"])
    if not amount_data.empty:
        amount_data["Amount band"] = pd.cut(amount_data.amount, bins=min(12, max(2, amount_data.amount.nunique())),
                                            duplicates="drop").astype(str)
        amount_data["Flag status"] = np.where(amount_data.predicted_anomaly, "Potential anomaly", "Not flagged")
        amount_counts = amount_data.groupby(["Amount band", "Flag status"], observed=False).size().unstack(fill_value=0)
        st.bar_chart(amount_counts, height=270)

    st.subheader("Filtered transaction details")
    preferred = ["transaction_id", "vendor_id", "transaction_date", "transaction_type", "amount",
                 "currency", "predicted_anomaly", "anomaly_score", "explanation"]
    shown = [column for column in preferred if column in filtered.columns]
    st.dataframe(filtered[shown], hide_index=True, use_container_width=True)
    flagged_details = filtered.loc[filtered.predicted_anomaly.astype(bool)].copy()
    if not flagged_details.empty:
        st.subheader("Interpretability · observed feature evidence")
        st.caption("These are recorded model inputs and baseline comparisons, not causal feature attributions. The score is not a probability.")
        ranked = flagged_details.sort_values("anomaly_score", ascending=False)
        transaction_ids = ranked.transaction_id.astype(str).tolist()
        selected_transaction = st.selectbox(
            "Inspect a flagged transaction", transaction_ids,
            format_func=lambda value: _transaction_label(ranked, value),
            key="anomaly_interpretability_transaction",
        )
        record = ranked.loc[ranked.transaction_id.astype(str) == selected_transaction].iloc[0]
        details = anomaly_feature_evidence(record.to_dict())
        if record.get("explanation"):
            st.info(str(record["explanation"]))
        evidence_rows = [
            ("Anomaly score (not probability)", details["anomaly_score"]),
            ("Observed amount", _with_currency(details["amount"], details["currency"])),
            ("Vendor training median", _with_currency(details["vendor_history_median_amount"], details["currency"])),
            ("Amount / vendor median", _format_ratio(details["amount_multiple_of_vendor_median"])),
            ("Vendor robust deviation", details["vendor_robust_amount_deviation"]),
            ("Global robust deviation", details["global_robust_amount_deviation"]),
            ("Vendor history rows", details["vendor_history_transaction_count"]),
            ("Transaction type / status", f"{details['transaction_type']} / {details['status']}"),
        ]
        st.dataframe(pd.DataFrame(evidence_rows, columns=["Observed field", "Value"]),
                     hide_index=True, use_container_width=True)
    st.markdown("**Model configuration**")
    st.json({key: value for key, value in conf.items() if key != "feature_columns"})
    st.caption("Predictions are loaded from the saved output file. The UI never retrains or rescales on page refresh.")


def _transaction_label(rows: pd.DataFrame, transaction_id: str) -> str:
    row = rows.loc[rows.transaction_id.astype(str) == transaction_id].iloc[0]
    return f"{transaction_id} · {row['vendor_id']} · score {float(row['anomaly_score']):.4f}"


def _with_currency(value: float | None, currency: str | None) -> str:
    if value is None:
        return "Unavailable"
    return f"{value:,.2f} {currency or 'dataset units'}"


def _format_ratio(value: float | None) -> str:
    return f"{value:.2f}×" if value is not None else "Unavailable"
