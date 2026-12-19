"""Generate the reproducible 10,000-row synthetic AP upload sample."""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "web" / "public" / "samples" / "ap_payment_snapshot.csv"
LABELS_PATH = ROOT / "experiments" / "ap_demo" / "ap_payment_snapshot_ground_truth.csv"
ROW_COUNT = 10_000
BASE_ROW_COUNT = ROW_COUNT - 6
SEED = 20_261_220
HEADERS = (
    "payment_id",
    "vendor_id",
    "invoice_number",
    "invoice_date",
    "payment_date",
    "amount",
    "currency",
    "payment_status",
)
LABEL_HEADERS = (
    "payment_id",
    "expected_amount_outlier",
    "duplicate_fixture",
    "near_match_control",
)


def _date_text(value: date) -> str:
    return value.isoformat()


def generate_ap_demo(
    sample_path: Path = SAMPLE_PATH,
    labels_path: Path = LABELS_PATH,
) -> tuple[int, int]:
    """Write the upload-ready payment CSV and separate synthetic ground-truth labels."""
    rng = random.Random(SEED)
    vendors = [f"VENDOR-{index:03d}" for index in range(1, 201)]
    vendor_weights = [1 / (index ** 0.8) for index in range(1, len(vendors) + 1)]
    vendor_currencies = {
        vendor: rng.choices(("INR", "USD", "EUR"), weights=(0.76, 0.17, 0.07), k=1)[0]
        for vendor in vendors
    }
    vendor_typical_amounts = {
        vendor: math.exp(rng.uniform(math.log(500), math.log(40_000)))
        for vendor in vendors
    }
    start_date = date(2024, 1, 1)
    date_range_days = (date(2026, 8, 31) - start_date).days
    rows: list[dict[str, str]] = []

    for index in range(1, BASE_ROW_COUNT + 1):
        vendor_id = rng.choices(vendors, weights=vendor_weights, k=1)[0]
        invoice_date = start_date + timedelta(days=rng.randrange(date_range_days + 1))
        payment_status = rng.choices(
            ("PAID", "PENDING", "OVERDUE"), weights=(0.78, 0.14, 0.08), k=1
        )[0]
        payment_date = ""
        if payment_status == "PAID":
            payment_date = _date_text(invoice_date + timedelta(days=rng.randint(3, 60)))

        amount = round(
            rng.lognormvariate(math.log(vendor_typical_amounts[vendor_id]), 0.45), 2
        )
        rows.append({
            "payment_id": f"PAY-{index:06d}",
            "vendor_id": vendor_id,
            "invoice_number": f"INV-{invoice_date.year}-{index:06d}",
            "invoice_date": _date_text(invoice_date),
            "payment_date": payment_date,
            "amount": f"{amount:.2f}",
            "currency": vendor_currencies[vendor_id],
            "payment_status": payment_status,
        })

    outlier_indexes = set(rng.sample(range(BASE_ROW_COUNT), 50))
    for index in outlier_indexes:
        row = rows[index]
        invoice_date = date.fromisoformat(row["invoice_date"])
        amount = float(row["amount"]) * rng.uniform(8, 15)
        row["amount"] = f"{amount:.2f}"
        row["payment_status"] = "PAID"
        row["payment_date"] = _date_text(invoice_date + timedelta(days=rng.randint(3, 60)))

    eligible_sources = [
        row for index, row in enumerate(rows)
        if index not in outlier_indexes and row["payment_status"] == "PAID"
    ]
    duplicate_sources = rng.sample(eligible_sources, 3)
    remaining_sources = [
        row for row in eligible_sources if row not in duplicate_sources
    ]
    near_match_sources = rng.sample(remaining_sources, 3)

    fixture_labels: dict[str, tuple[int, int, int]] = {
        row["payment_id"]: (0, 0, 0) for row in rows
    }
    for source in duplicate_sources:
        duplicate = dict(source)
        duplicate["payment_id"] = f"PAY-{len(rows) + 1:06d}"
        duplicate["payment_date"] = _date_text(
            date.fromisoformat(source["payment_date"]) + timedelta(days=7)
        )
        rows.append(duplicate)
        fixture_labels[source["payment_id"]] = (0, 1, 0)
        fixture_labels[duplicate["payment_id"]] = (0, 1, 0)

    for source in near_match_sources:
        near_match = dict(source)
        near_match["payment_id"] = f"PAY-{len(rows) + 1:06d}"
        near_match["amount"] = f"{float(source['amount']) + 1:.2f}"
        rows.append(near_match)
        fixture_labels[source["payment_id"]] = (0, 0, 1)
        fixture_labels[near_match["payment_id"]] = (0, 0, 1)

    for index in outlier_indexes:
        fixture_labels[rows[index]["payment_id"]] = (1, 0, 0)

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", encoding="utf-8", newline="") as sample_file:
        writer = csv.DictWriter(sample_file, fieldnames=HEADERS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    with labels_path.open("w", encoding="utf-8", newline="") as labels_file:
        writer = csv.writer(labels_file, lineterminator="\n")
        writer.writerow(LABEL_HEADERS)
        writer.writerows(
            (row["payment_id"], *fixture_labels[row["payment_id"]])
            for row in rows
        )

    return len(rows), len(outlier_indexes)


if __name__ == "__main__":
    row_count, outlier_count = generate_ap_demo()
    print(f"Generated AP upload sample: {row_count:,} rows")
    print(f"Generated synthetic outlier labels: {outlier_count}")
