"""Generate reproducible synthetic financial datasets for FinSight AI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

SEED = 2025
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CATEGORIES = ("Technology", "Consulting", "Logistics", "Utilities", "Marketing", "Office Supplies")


def generate_vendors(rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    """Return 100 synthetic vendors."""
    return pd.DataFrame([
        {"vendor_id": f"V{i:04d}", "vendor_name": fake.company(),
         "country": fake.country(), "category": str(rng.choice(CATEGORIES)),
         "payment_terms_days": int(rng.choice([15, 30, 45, 60]))}
        for i in range(1, 101)
    ])


def generate_transactions(vendors: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return 10,000 transactions, including exactly 50 labeled injected anomalies."""
    n, anomaly_count = 10_000, 50
    anomalies = np.zeros(n, dtype=np.int8)
    anomalies[rng.choice(n, anomaly_count, replace=False)] = 1
    amounts = rng.lognormal(mean=8.0, sigma=0.7, size=n)
    amounts[anomalies == 1] = rng.uniform(100_000, 500_000, anomaly_count)
    return pd.DataFrame({
        "transaction_id": [f"T{i:06d}" for i in range(1, n + 1)],
        "vendor_id": rng.choice(vendors["vendor_id"].to_numpy(), n),
        "transaction_date": rng.choice(pd.date_range("2025-01-01", "2026-12-31").to_numpy(), n),
        "transaction_type": rng.choice(["INFLOW", "OUTFLOW"], n),
        "amount": np.round(amounts, 2), "currency": rng.choice(["INR", "USD", "EUR"], n),
        "status": rng.choice(["COMPLETED", "PENDING", "FAILED"], n, p=[0.85, 0.10, 0.05]),
        "is_anomaly": anomalies,
    })


def generate_payments(vendors: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return 2,000 payments with unpaid dates represented as null."""
    invoice_dates = pd.to_datetime(rng.choice(pd.date_range("2025-01-01", "2026-12-31").to_numpy(), 2_000))
    terms = rng.choice([15, 30, 45, 60], 2_000)
    due_dates = invoice_dates + pd.to_timedelta(terms, unit="D")
    statuses = rng.choice(["PAID", "PENDING", "OVERDUE"], 2_000, p=[0.70, 0.18, 0.12])
    offsets = rng.integers(0, 61, 2_000)
    payment_dates: list[object] = []
    for i, status in enumerate(statuses):
        if status == "PAID":
            payment_dates.append(due_dates[i] + pd.Timedelta(days=int(min(offsets[i], 30))))
        else:
            payment_dates.append(pd.NaT)
    return pd.DataFrame({
        "payment_id": [f"P{i:05d}" for i in range(1, 2_001)],
        "vendor_id": rng.choice(vendors["vendor_id"].to_numpy(), 2_000),
        "invoice_date": invoice_dates, "due_date": due_dates,
        "payment_date": payment_dates,
        "amount": np.round(rng.lognormal(8.0, 0.65, 2_000), 2),
        "payment_status": statuses,
    })


def generate_cash_balances(rng: np.random.Generator) -> pd.DataFrame:
    """Return monthly balances with exact arithmetic and continuous opening balances."""
    opening = 1_000_000.0
    rows = []
    for month in pd.date_range("2025-01-01", "2026-12-01", freq="MS"):
        inflows = round(float(rng.uniform(350_000, 900_000)), 2)
        outflows = round(float(rng.uniform(300_000, 800_000)), 2)
        closing = round(opening + inflows - outflows, 2)
        rows.append({"month": month.strftime("%Y-%m"), "opening_balance": opening,
                     "total_inflows": inflows, "total_outflows": outflows,
                     "closing_balance": closing})
        opening = closing
    return pd.DataFrame(rows)


def generate_all(output_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Generate all datasets and save them as CSV files in *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng, fake = np.random.default_rng(SEED), Faker()
    fake.seed_instance(SEED)
    vendors = generate_vendors(rng, fake)
    datasets = {
        "vendors": vendors,
        "transactions": generate_transactions(vendors, rng),
        "payments": generate_payments(vendors, rng),
        "cash_balances": generate_cash_balances(rng),
    }
    for name, frame in datasets.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    return datasets


if __name__ == "__main__":
    generated = generate_all()
    for name, frame in generated.items():
        print(f"Generated {name}.csv: {len(frame):,} records")
