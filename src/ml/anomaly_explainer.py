"""Human-readable, explicitly non-causal explanations for model flags."""

from __future__ import annotations

from typing import Any, Mapping


def explain_transaction(transaction: Mapping[str, Any], context: Mapping[str, Any],
                        predicted_anomaly: bool) -> str:
    """Explain observable feature deviations without asserting fraud or causality."""
    if not predicted_anomaly:
        return "Isolation Forest did not flag this transaction; this is not proof that it is risk-free."

    amount = transaction.get("amount")
    currency = str(transaction.get("currency") or "")
    median = context.get("vendor_history_median_amount")
    vendor_deviation = float(context.get("vendor_robust_amount_deviation", 0.0) or 0.0)
    global_deviation = float(context.get("global_robust_amount_deviation", 0.0) or 0.0)
    vendor_count = int(context.get("vendor_history_transaction_count", 0) or 0)
    reasons: list[str] = []

    try:
        amount_value = float(amount)
    except (TypeError, ValueError):
        amount_value = None
    try:
        median_value = float(median)
    except (TypeError, ValueError):
        median_value = None

    if (amount_value is not None and median_value is not None and median_value > 0
            and amount_value >= 3 * median_value):
        ratio = amount_value / median_value
        reasons.append(
            f"amount {amount_value:,.2f} {currency} is {ratio:.1f}× the vendor's training-period median "
            f"({median_value:,.2f}) across {vendor_count} transactions"
        )
    if vendor_deviation >= 3.0:
        reasons.append(f"amount is {vendor_deviation:.1f} robust deviations above this vendor's baseline")
    if global_deviation >= 3.0:
        overall = context.get("overall_training_median_amount")
        try:
            overall_value = float(overall)
            reasons.append(
                f"amount is {global_deviation:.1f} robust deviations above the overall pattern "
                f"(training median {overall_value:,.2f})"
            )
        except (TypeError, ValueError):
            reasons.append(f"amount is {global_deviation:.1f} robust deviations above the overall pattern")
    if not reasons:
        reasons.append("the combined amount, vendor-history, category, and calendar features are less typical")
    return ("Potential anomaly requiring investigation: " + "; ".join(reasons) +
            ". This is an Isolation Forest signal, not a finding of fraud.")
