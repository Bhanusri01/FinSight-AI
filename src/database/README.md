# FinSight AI Database

The four CSV datasets in `data/raw/` are synthetic and reproducible. This module loads them into SQLite without modifying the source CSV files.

## CSV datasets

| File | Rows | Columns |
|---|---:|---|
| `vendors.csv` | 100 | `vendor_id`, `vendor_name`, `country`, `category`, `payment_terms_days` |
| `transactions.csv` | 10,000 | `transaction_id`, `vendor_id`, `transaction_date`, `transaction_type`, `amount`, `currency`, `status`, `is_anomaly` |
| `payments.csv` | 2,000 | `payment_id`, `vendor_id`, `invoice_date`, `due_date`, `payment_date`, `amount`, `payment_status` |
| `cash_balances.csv` | 24 | `month`, `opening_balance`, `total_inflows`, `total_outflows`, `closing_balance` |

## Database schema and relationships

The default database is `data/finsight.db`. It contains four tables:

- `vendors`: primary key `vendor_id`, vendor descriptors, and payment terms.
- `transactions`: primary key `transaction_id`; `vendor_id` references `vendors.vendor_id`. Dates use SQLite date values, amounts use SQLAlchemy `Numeric(18, 2)`, and `is_anomaly` is boolean.
- `payments`: primary key `payment_id`; `vendor_id` references `vendors.vendor_id`. Invoice/due dates are required; unpaid payments retain a null `payment_date`.
- `cash_balances`: `month` (first day of month) is the primary key; all balances and flows use `Numeric(18, 2)`.

Indexes support vendor/category lookups, transaction date/type/vendor/anomaly filtering, and payment vendor/due-date/status filtering. SQLite foreign key enforcement is enabled on every connection. Repeated loads use primary-key conflict-ignore behavior, so existing rows are not duplicated or overwritten.

## Load the database

From the project root, using the existing virtual environment:

```powershell
.\venv\Scripts\python.exe src/database/load_database.py
```

The loader inserts all four tables in one transaction and reports the number of new rows per table. It is safe to rerun. For programmatic use, call `load_database(data_dir=Path(...), db_path=Path(...))`.

## Example queries

Reusable parameterized functions are in `src/database/query_engine.py`:

```python
from datetime import date
from src.database.query_engine import (
    total_inflows_and_outflows,
    top_vendors_by_transaction_volume,
    overdue_payment_analysis,
    unusual_transactions,
)

totals = total_inflows_and_outflows(date(2025, 1, 1), date(2025, 12, 31))
top_vendors = top_vendors_by_transaction_volume(limit=5)
overdue = overdue_payment_analysis(date(2026, 12, 31))
anomalies = unusual_transactions(min_amount=100_000)
```

Other functions provide monthly transaction cash-flow summaries, top vendors by payment amount, and monthly recorded closing cash balances. Inflows/outflows are grouped by currency to avoid combining unlike currencies.

## Validate and test

```powershell
.\venv\Scripts\python.exe src/database/validate_database.py
.\venv\Scripts\python.exe -m pytest tests/test_database.py tests/test_data_generation.py
```

The database validator compares row counts and stored financial amounts to the CSVs, and checks the schema, primary keys, nullability, and foreign keys. Tests use temporary SQLite databases, leaving `data/finsight.db` untouched. The CSV generation and validation commands are documented in `generate_data.py` and `validate_data.py`; the source data should not be regenerated as part of database loading.
