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


def anomaly_feature_evidence(transaction: Mapping[str, Any]) -> dict[str, Any]:
    """Expose observed score context for review without claiming feature attribution.

    These fields are measured values from the saved scoring output. The Isolation
    Forest score is not a probability, and baseline comparisons are descriptive
    context rather than causal or additive explanations of the model decision.
    """
    amount = _as_finite_float(transaction.get("amount"))
    vendor_median = _as_finite_float(transaction.get("vendor_history_median_amount"))
    overall_median = _as_finite_float(transaction.get("overall_training_median_amount"))
    vendor_count = _as_finite_float(transaction.get("vendor_history_transaction_count"))
    return {
        "transaction_id": transaction.get("transaction_id"),
        "potential_anomaly": bool(transaction.get("predicted_anomaly", False)),
        "anomaly_score": _as_finite_float(transaction.get("anomaly_score")),
        "score_is_probability": False,
        "amount": amount,
        "currency": transaction.get("currency"),
        "vendor_history_median_amount": vendor_median,
        "amount_multiple_of_vendor_median": (
            amount / vendor_median if amount is not None and vendor_median is not None
            and vendor_median > 0 else None
        ),
        "overall_training_median_amount": overall_median,
        "vendor_history_transaction_count": int(vendor_count) if vendor_count is not None else None,
        "vendor_robust_amount_deviation": _as_finite_float(
            transaction.get("vendor_robust_amount_deviation")),
        "global_robust_amount_deviation": _as_finite_float(
            transaction.get("global_robust_amount_deviation")),
        "transaction_type": transaction.get("transaction_type"),
        "status": transaction.get("status"),
    }


def _as_finite_float(value: Any) -> float | None:
    """Convert numeric-like values without returning NaN or infinity."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None
