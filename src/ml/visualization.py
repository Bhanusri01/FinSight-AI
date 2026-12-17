"""Save clear matplotlib visualizations for transaction anomaly review."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_MPL_CACHE = ROOT / "experiments" / "anomaly_detection" / ".matplotlib_cache"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def create_visualizations(predictions: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Create flagged-count, amount, score, vendor, and score/amount plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if predictions.empty:
        return []
    required = {"predicted_anomaly", "amount", "anomaly_score", "vendor_id"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing visualization fields: {', '.join(sorted(missing))}")
    flagged = predictions["predicted_anomaly"].astype(bool)
    colors = ["#4c78a8", "#e45756"]
    outputs: list[Path] = []

    fig, axis = plt.subplots(figsize=(6, 4))
    counts = predictions.assign(_flagged=flagged).groupby("_flagged").size().reindex([False, True], fill_value=0)
    axis.bar(["Normal", "Flagged"], counts.values, color=colors)
    axis.set(title="Transaction predictions", ylabel="Transactions")
    fig.tight_layout()
    outputs.append(_save(fig, output_dir / "normal_vs_flagged.png"))

    fig, axis = plt.subplots(figsize=(8, 4))
    for value, label, color in [(False, "Normal", colors[0]), (True, "Flagged", colors[1])]:
        values = pd.to_numeric(predictions.loc[flagged == value, "amount"], errors="coerce").dropna()
        if len(values):
            axis.hist(values, bins=40, alpha=0.65, label=label, color=color)
    axis.set_xscale("log")
    axis.set(title="Transaction amount distribution", xlabel="Amount (log scale)", ylabel="Frequency")
    axis.legend()
    fig.tight_layout()
    outputs.append(_save(fig, output_dir / "amount_distribution.png"))

    fig, axis = plt.subplots(figsize=(8, 4))
    for value, label, color in [(False, "Normal", colors[0]), (True, "Flagged", colors[1])]:
        values = pd.to_numeric(predictions.loc[flagged == value, "anomaly_score"], errors="coerce").dropna()
        if len(values):
            axis.hist(values, bins=40, alpha=0.65, label=label, color=color)
    axis.set(title="Isolation Forest anomaly score distribution", xlabel="Anomaly score (higher is more unusual)", ylabel="Frequency")
    axis.legend()
    fig.tight_layout()
    outputs.append(_save(fig, output_dir / "anomaly_score_distribution.png"))

    vendor_counts = predictions.loc[flagged].groupby("vendor_id").size().sort_values(ascending=False).head(20)
    fig, axis = plt.subplots(figsize=(10, 5))
    vendor_counts.sort_values().plot.barh(ax=axis, color=colors[1])
    axis.set(title="Flagged transactions by vendor (top 20)", xlabel="Flagged transactions", ylabel="Vendor ID")
    fig.tight_layout()
    outputs.append(_save(fig, output_dir / "anomaly_count_by_vendor.png"))

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(pd.to_numeric(predictions["amount"], errors="coerce"),
                 pd.to_numeric(predictions["anomaly_score"], errors="coerce"),
                 c=flagged.map({False: colors[0], True: colors[1]}), alpha=0.55, s=14)
    axis.set_xscale("log")
    axis.set(title="Anomaly score versus transaction amount", xlabel="Amount (log scale)", ylabel="Anomaly score")
    fig.tight_layout()
    outputs.append(_save(fig, output_dir / "score_vs_amount.png"))
    return outputs


def _save(figure: plt.Figure, path: Path) -> Path:
    """Write one closed plot and return its path."""
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path
