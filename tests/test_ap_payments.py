import csv
from pathlib import Path

import pytest

from src.ap_payments import (
    MAX_CSV_BYTES,
    get_ap_payment_batch,
    import_ap_payments,
    list_ap_payment_imports,
    list_duplicate_groups,
)


CSV_WITH_DUPLICATE = """payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status
PAY-1001,VENDOR-001,INV-041,2026-02-01,2026-02-10,1250.00,INR,PAID
PAY-1002,vendor-001,inv-041,2026-02-01,2026-02-14,1250.00,INR,PAID
PAY-1003,VENDOR-001,INV-041,2026-02-01,2026-02-15,1251.00,INR,PAID
PAY-1004,VENDOR-001,INV-041,2026-02-01,,1250.00,INR,PENDING
PAY-1005,VENDOR-001,INV-041,2026-02-01,2026-02-16,1250.00,USD,PAID
"""


def test_import_is_separate_idempotent_and_flags_only_exact_paid_matches(tmp_path):
    database = tmp_path / "cases.db"

    imported = import_ap_payments(CSV_WITH_DUPLICATE, "payments.csv", database)
    repeated = import_ap_payments(CSV_WITH_DUPLICATE, "payments.csv", database)
    result = list_duplicate_groups(database)

    assert imported["created"]
    assert imported["row_count"] == 5
    assert not repeated["created"]
    assert repeated["batch_id"] == imported["batch_id"]
    assert len(list_ap_payment_imports(database)) == 1
    assert result["latest_import"]["batch_id"] == imported["batch_id"]
    assert len(result["duplicate_groups"]) == 1
    candidate = result["duplicate_groups"][0]
    assert candidate["payment_count"] == 2
    assert candidate["possible_duplicate_amount"] == "1250.00"
    assert {payment["payment_id"] for payment in candidate["payments"]} == {
        "PAY-1001",
        "PAY-1002",
    }
    assert candidate["vendor_history"]["record_count"] == 5
    assert candidate["vendor_history"]["payment_status_counts"] == {
        "PAID": 4,
        "PENDING": 1,
    }
    assert candidate["vendor_history"]["paid_amount_by_currency"] == {
        "INR": "3751.00",
        "USD": "1250.00",
    }
    assert len(candidate["same_invoice_records"]) == 5
    assert all(check["matched"] for check in candidate["rule_checks"])


def test_new_upload_is_an_independent_snapshot_and_becomes_current(tmp_path):
    database = tmp_path / "cases.db"
    first = import_ap_payments(CSV_WITH_DUPLICATE, "first.csv", database)
    second_csv = CSV_WITH_DUPLICATE.replace("PAY-1002", "PAY-2002").replace(
        "1250.00,INR,PAID\nPAY-1003", "1252.00,INR,PAID\nPAY-1003"
    )

    second = import_ap_payments(second_csv, "second.csv", database)
    latest = list_duplicate_groups(database)
    previous = list_duplicate_groups(database, batch_id=first["batch_id"])

    assert second["batch_id"] != first["batch_id"]
    assert latest["latest_import"]["batch_id"] == second["batch_id"]
    assert latest["duplicate_groups"] == []
    assert len(previous["duplicate_groups"]) == 1
    assert len(list_ap_payment_imports(database)) == 2


@pytest.mark.parametrize(("csv_text", "error"), [
    (
        "payment_id,vendor_id,invoice_number\nPAY-1,V-1,I-1\n",
        "headers must match",
    ),
    (
        CSV_WITH_DUPLICATE.replace("2026-02-01", "02/01/2026", 1),
        "invoice_date must use YYYY-MM-DD",
    ),
    (
        CSV_WITH_DUPLICATE.replace("2026-02-10", "", 1),
        "PAID record requires payment_date",
    ),
    (
        CSV_WITH_DUPLICATE.replace("PAY-1002", "PAY-1001", 1),
        "appears more than once",
    ),
    (
        "payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status\n"
        "PAY-1,\"V-1,INV-1,2026-02-01,2026-02-10,250.00,INR,PAID\n",
        "CSV format error",
    ),
])
def test_import_rejects_malformed_payment_data(tmp_path, csv_text, error):
    with pytest.raises(ValueError, match=error):
        import_ap_payments(csv_text, "payments.csv", tmp_path / "cases.db")


def test_import_rejects_non_csv_filename(tmp_path):
    with pytest.raises(ValueError, match="\\.csv filename"):
        import_ap_payments(CSV_WITH_DUPLICATE, "payments.txt", tmp_path / "cases.db")


@pytest.mark.parametrize("amount", ["1250.001", "9" * 100])
def test_import_rejects_unrepresentable_amounts(tmp_path, amount):
    csv_text = CSV_WITH_DUPLICATE.replace("1250.00", amount, 1)

    with pytest.raises(ValueError, match="at most two decimal places"):
        import_ap_payments(csv_text, "payments.csv", tmp_path / "cases.db")


def test_included_demo_csv_has_10000_rows_and_ground_truth_labels(tmp_path):
    sample_path = (
        Path(__file__).resolve().parents[1]
        / "web"
        / "public"
        / "samples"
        / "ap_payment_snapshot.csv"
    )
    result = import_ap_payments(
        sample_path.read_text(encoding="utf-8"),
        sample_path.name,
        tmp_path / "cases.db",
    )
    labels_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "ap_demo"
        / "ap_payment_snapshot_ground_truth.csv"
    )
    with labels_path.open(encoding="utf-8", newline="") as labels_file:
        labels = list(csv.DictReader(labels_file))

    assert sample_path.stat().st_size <= MAX_CSV_BYTES
    assert result["row_count"] == 10_000
    assert result["duplicate_group_count"] == 3
    assert len(labels) == 10_000
    assert sum(int(row["expected_amount_outlier"]) for row in labels) == 50
    assert sum(int(row["duplicate_fixture"]) for row in labels) == 6
    assert sum(int(row["near_match_control"]) for row in labels) == 6


def test_batch_lookup_returns_only_the_requested_snapshot(tmp_path):
    database = tmp_path / "cases.db"
    first = import_ap_payments(CSV_WITH_DUPLICATE, "first.csv", database)
    second = import_ap_payments(
        CSV_WITH_DUPLICATE.replace("PAY-1001", "PAY-2001"),
        "second.csv",
        database,
    )

    result = get_ap_payment_batch(first["batch_id"], database)

    assert result is not None
    assert result["batch"]["filename"] == "first.csv"
    assert len(result["payments"]) == 5
    assert {row["payment_id"] for row in result["payments"]} == {
        "PAY-1001", "PAY-1002", "PAY-1003", "PAY-1004", "PAY-1005",
    }
    assert get_ap_payment_batch("missing", database) is None
    assert second["batch_id"] != first["batch_id"]
