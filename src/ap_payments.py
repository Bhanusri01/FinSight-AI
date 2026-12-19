"""Import a supported local AP CSV and identify exact paid-invoice repeats."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
import uuid
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.case_management import CASE_DB_PATH

MAX_CSV_BYTES = 2_000_000
MAX_CSV_ROWS = 10_000
REQUIRED_COLUMNS = (
    "payment_id",
    "vendor_id",
    "invoice_number",
    "invoice_date",
    "payment_date",
    "amount",
    "currency",
    "payment_status",
)
PAYMENT_STATUSES = frozenset({"PAID", "PENDING", "OVERDUE"})


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS ap_payment_imports (
            batch_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            content_sha256 TEXT NOT NULL UNIQUE,
            row_count INTEGER NOT NULL,
            imported_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ap_payment_records (
            batch_id TEXT NOT NULL REFERENCES ap_payment_imports(batch_id),
            payment_id TEXT NOT NULL,
            vendor_id TEXT NOT NULL,
            vendor_key TEXT NOT NULL,
            invoice_number TEXT NOT NULL,
            invoice_key TEXT NOT NULL,
            invoice_date TEXT NOT NULL,
            payment_date TEXT,
            amount TEXT NOT NULL,
            currency TEXT NOT NULL,
            payment_status TEXT NOT NULL,
            PRIMARY KEY (batch_id, payment_id)
        );
        CREATE INDEX IF NOT EXISTS ix_ap_payment_duplicate_key
            ON ap_payment_records(
                batch_id, payment_status, vendor_key, invoice_key,
                invoice_date, currency, amount
            );
        """
    )


def _clean_filename(filename: str) -> str:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name or not name.lower().endswith(".csv"):
        raise ValueError("Choose a CSV file with a .csv filename.")
    return name[:255]


def _normalized_key(value: str) -> str:
    return " ".join(value.split()).casefold()


def _parse_date(value: str, column: str, line_number: int, *, optional: bool = False) -> str | None:
    text = value.strip()
    if optional and not text:
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"Row {line_number}: {column} must use YYYY-MM-DD format."
        ) from None
    if parsed.isoformat() != text:
        raise ValueError(f"Row {line_number}: {column} must use YYYY-MM-DD format.")
    return parsed.isoformat()


def _iter_csv_rows(reader: csv.DictReader):
    try:
        yield from reader
    except csv.Error as exc:
        raise ValueError(f"CSV format error near row {reader.line_num}: {exc}") from exc


def _parse_rows(csv_text: str, filename: str) -> tuple[str, str, list[dict[str, str | None]]]:
    safe_filename = _clean_filename(filename)
    try:
        raw_bytes = csv_text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("CSV content must be valid UTF-8 text.") from None
    if not raw_bytes or len(raw_bytes) > MAX_CSV_BYTES:
        raise ValueError("CSV content must be between 1 byte and 2 MB.")
    if "\x00" in csv_text:
        raise ValueError("CSV contains a null character.")

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff"), newline=""), strict=True)
    try:
        source_headers = reader.fieldnames
    except csv.Error as exc:
        raise ValueError(f"CSV header is malformed: {exc}") from exc
    if not source_headers:
        raise ValueError("CSV must include a header row.")
    headers = [header.strip().lower() for header in source_headers]
    if len(headers) != len(set(headers)):
        raise ValueError("CSV column names must be unique.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(headers))
    extra = sorted(set(headers) - set(REQUIRED_COLUMNS))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing columns: {', '.join(missing)}")
        if extra:
            parts.append(f"unsupported columns: {', '.join(extra)}")
        raise ValueError(
            "CSV headers must match the supported AP format (" + "; ".join(parts) + ")."
        )
    reader.fieldnames = headers

    rows: list[dict[str, str | None]] = []
    seen_ids: set[str] = set()
    for row in _iter_csv_rows(reader):
        line_number = reader.line_num
        if row.get(None) is not None:
            raise ValueError(f"Row {line_number}: contains more values than the header.")
        values = {str(key): (value or "").strip() for key, value in row.items() if key is not None}
        if not any(values.values()):
            continue
        if len(rows) >= MAX_CSV_ROWS:
            raise ValueError(f"CSV may contain at most {MAX_CSV_ROWS:,} data rows.")

        payment_id = values["payment_id"]
        vendor_id = values["vendor_id"]
        invoice_number = values["invoice_number"]
        if not payment_id or len(payment_id) > 100:
            raise ValueError(f"Row {line_number}: payment_id is required and must be at most 100 characters.")
        if payment_id in seen_ids:
            raise ValueError(f"Row {line_number}: payment_id {payment_id!r} appears more than once.")
        seen_ids.add(payment_id)
        if not vendor_id or len(vendor_id) > 100:
            raise ValueError(f"Row {line_number}: vendor_id is required and must be at most 100 characters.")
        if not invoice_number or len(invoice_number) > 200:
            raise ValueError(f"Row {line_number}: invoice_number is required and must be at most 200 characters.")

        invoice_date = _parse_date(values["invoice_date"], "invoice_date", line_number)
        payment_date = _parse_date(
            values["payment_date"], "payment_date", line_number, optional=True
        )
        try:
            amount = Decimal(values["amount"])
        except InvalidOperation:
            raise ValueError(f"Row {line_number}: amount must be a positive decimal value.") from None
        if not amount.is_finite() or amount <= 0:
            raise ValueError(f"Row {line_number}: amount must be positive with at most two decimal places.")
        try:
            has_valid_scale = amount == amount.quantize(Decimal("0.01"))
        except InvalidOperation:
            has_valid_scale = False
        if not has_valid_scale:
            raise ValueError(f"Row {line_number}: amount must be positive with at most two decimal places.")

        currency = values["currency"].upper()
        if not re.fullmatch(r"[A-Z]{3}", currency):
            raise ValueError(f"Row {line_number}: currency must be a three-letter code such as INR or USD.")
        payment_status = values["payment_status"].upper()
        if payment_status not in PAYMENT_STATUSES:
            raise ValueError(
                f"Row {line_number}: payment_status must be PAID, PENDING, or OVERDUE."
            )
        if payment_status == "PAID" and payment_date is None:
            raise ValueError(f"Row {line_number}: a PAID record requires payment_date.")

        rows.append({
            "payment_id": payment_id,
            "vendor_id": vendor_id,
            "vendor_key": _normalized_key(vendor_id),
            "invoice_number": invoice_number,
            "invoice_key": _normalized_key(invoice_number),
            "invoice_date": invoice_date,
            "payment_date": payment_date,
            "amount": format(amount, ".2f"),
            "currency": currency,
            "payment_status": payment_status,
        })

    if not rows:
        raise ValueError("CSV must contain at least one valid payment row.")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return safe_filename, digest, rows


def _duplicate_groups(connection: sqlite3.Connection, batch_id: str) -> list[dict[str, Any]]:
    rows = connection.execute(
        """SELECT payment_id, vendor_id, vendor_key, invoice_number, invoice_key,
                  invoice_date, payment_date, amount, currency, payment_status
           FROM ap_payment_records
           WHERE batch_id = ?
           ORDER BY vendor_key, invoice_key, invoice_date, currency, amount, payment_id""",
        (batch_id,),
    ).fetchall()
    grouped: dict[tuple[str, str, str, str, str], list[sqlite3.Row]] = defaultdict(list)
    vendor_rows: dict[str, list[sqlite3.Row]] = defaultdict(list)
    invoice_rows: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        vendor_rows[row["vendor_key"]].append(row)
        invoice_rows[(row["vendor_key"], row["invoice_key"])].append(row)
        if row["payment_status"] != "PAID":
            continue
        key = (
            row["vendor_key"],
            row["invoice_key"],
            row["invoice_date"],
            row["currency"],
            row["amount"],
        )
        grouped[key].append(row)

    vendor_summaries: dict[str, dict[str, Any]] = {}
    for vendor_key, vendor_history in vendor_rows.items():
        paid_totals: dict[str, Decimal] = defaultdict(Decimal)
        for payment in vendor_history:
            if payment["payment_status"] == "PAID":
                paid_totals[payment["currency"]] += Decimal(payment["amount"])
        vendor_summaries[vendor_key] = {
            "record_count": len(vendor_history),
            "payment_status_counts": dict(Counter(
                payment["payment_status"] for payment in vendor_history
            )),
            "paid_amount_by_currency": {
                currency: format(total, ".2f")
                for currency, total in sorted(paid_totals.items())
            },
        }
    for history in invoice_rows.values():
        history.sort(
            key=lambda payment: (payment["payment_date"] or "", payment["payment_id"]),
            reverse=True,
        )

    groups: list[dict[str, Any]] = []
    for key, payments in grouped.items():
        if len(payments) < 2:
            continue
        identity = json.dumps([batch_id, *key], ensure_ascii=True, separators=(",", ":"))
        duplicate_id = "DP-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        amount = Decimal(payments[0]["amount"])
        invoice_history = invoice_rows[(key[0], key[1])]
        groups.append({
            "duplicate_id": duplicate_id,
            "batch_id": batch_id,
            "vendor_id": payments[0]["vendor_id"],
            "invoice_number": payments[0]["invoice_number"],
            "invoice_date": payments[0]["invoice_date"],
            "amount": format(amount, ".2f"),
            "currency": payments[0]["currency"],
            "payment_count": len(payments),
            "possible_duplicate_amount": format(amount * (len(payments) - 1), ".2f"),
            "payments": [
                {
                    "payment_id": row["payment_id"],
                    "payment_date": row["payment_date"],
                    "payment_status": row["payment_status"],
                }
                for row in payments
            ],
            "rule_checks": [
                {"field": "vendor_id", "matched": True, "value": payments[0]["vendor_id"]},
                {"field": "invoice_number", "matched": True, "value": payments[0]["invoice_number"]},
                {"field": "invoice_date", "matched": True, "value": payments[0]["invoice_date"]},
                {"field": "amount", "matched": True, "value": format(amount, ".2f")},
                {"field": "currency", "matched": True, "value": payments[0]["currency"]},
                {"field": "payment_status", "matched": True, "value": "PAID"},
            ],
            "vendor_history": vendor_summaries[key[0]],
            "same_invoice_records": [
                {
                    "payment_id": payment["payment_id"],
                    "invoice_date": payment["invoice_date"],
                    "payment_date": payment["payment_date"],
                    "amount": payment["amount"],
                    "currency": payment["currency"],
                    "payment_status": payment["payment_status"],
                }
                for payment in invoice_history[:20]
            ],
            "same_invoice_records_truncated": len(invoice_history) > 20,
            "interpretation": (
                "Possible exact repeat: same vendor, invoice number, invoice date, "
                "amount and currency were marked PAID more than once. Human review is required."
            ),
        })
    return groups


def import_ap_payments(
    csv_text: str,
    filename: str,
    db_path: str | Path = CASE_DB_PATH,
) -> dict[str, Any]:
    safe_filename, digest, rows = _parse_rows(csv_text, filename)
    batch_id = str(uuid.uuid4())
    imported_at = datetime.now(timezone.utc).isoformat()
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            existing = connection.execute(
                "SELECT * FROM ap_payment_imports WHERE content_sha256 = ?", (digest,)
            ).fetchone()
            if existing is not None:
                batch = dict(existing)
                batch["created"] = False
                batch["duplicate_group_count"] = len(_duplicate_groups(connection, existing["batch_id"]))
                return batch

            connection.execute(
                """INSERT INTO ap_payment_imports
                   (batch_id, filename, content_sha256, row_count, imported_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (batch_id, safe_filename, digest, len(rows), imported_at),
            )
            connection.executemany(
                """INSERT INTO ap_payment_records
                   (batch_id, payment_id, vendor_id, vendor_key, invoice_number,
                    invoice_key, invoice_date, payment_date, amount, currency, payment_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        batch_id,
                        row["payment_id"],
                        row["vendor_id"],
                        row["vendor_key"],
                        row["invoice_number"],
                        row["invoice_key"],
                        row["invoice_date"],
                        row["payment_date"],
                        row["amount"],
                        row["currency"],
                        row["payment_status"],
                    )
                    for row in rows
                ],
            )
            group_count = len(_duplicate_groups(connection, batch_id))
    return {
        "batch_id": batch_id,
        "filename": safe_filename,
        "content_sha256": digest,
        "row_count": len(rows),
        "imported_at": imported_at,
        "created": True,
        "duplicate_group_count": group_count,
    }


def list_ap_payment_imports(
    db_path: str | Path = CASE_DB_PATH,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 100:
        raise ValueError("Import limit must be between 1 and 100.")
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        rows = connection.execute(
            """SELECT i.batch_id, i.filename, i.content_sha256, i.row_count, i.imported_at,
                      COUNT(r.payment_id) AS stored_payment_count
               FROM ap_payment_imports i
               LEFT JOIN ap_payment_records r ON r.batch_id = i.batch_id
               GROUP BY i.batch_id
               ORDER BY i.imported_at DESC, i.batch_id DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_ap_payment_batch(
    batch_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> dict[str, Any] | None:
    """Return one uploaded snapshot and its payment rows for case-scoped analysis."""
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        batch = connection.execute(
            """SELECT batch_id, filename, content_sha256, row_count, imported_at
               FROM ap_payment_imports WHERE batch_id = ?""",
            (batch_id,),
        ).fetchone()
        if batch is None:
            return None
        payments = connection.execute(
            """SELECT payment_id, vendor_id, invoice_number, invoice_date, payment_date,
                      amount, currency, payment_status
               FROM ap_payment_records
               WHERE batch_id = ?
               ORDER BY payment_date, payment_id""",
            (batch_id,),
        ).fetchall()
    return {"batch": dict(batch), "payments": [dict(row) for row in payments]}


def list_duplicate_groups(
    db_path: str | Path = CASE_DB_PATH,
    *,
    batch_id: str | None = None,
) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        if batch_id is None:
            batch = connection.execute(
                """SELECT batch_id, filename, content_sha256, row_count, imported_at
                   FROM ap_payment_imports
                   ORDER BY imported_at DESC, batch_id DESC LIMIT 1"""
            ).fetchone()
        else:
            batch = connection.execute(
                """SELECT batch_id, filename, content_sha256, row_count, imported_at
                   FROM ap_payment_imports WHERE batch_id = ?""",
                (batch_id,),
            ).fetchone()
        if batch is None:
            return {"latest_import": None, "duplicate_groups": []}
        return {
            "latest_import": dict(batch),
            "duplicate_groups": _duplicate_groups(connection, batch["batch_id"]),
        }


def get_duplicate_group(
    batch_id: str,
    duplicate_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> dict[str, Any] | None:
    result = list_duplicate_groups(db_path, batch_id=batch_id)
    return next(
        (group for group in result["duplicate_groups"] if group["duplicate_id"] == duplicate_id),
        None,
    )
