"""Local persistence for human review of saved anomaly predictions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CASE_DB_PATH = ROOT / "data" / "finsight_cases.db"
CASE_STATUSES = frozenset({"new", "under_review", "escalated", "resolved", "dismissed"})
FINAL_CASE_STATUSES = frozenset({"resolved", "dismissed"})
CASE_SOURCE_TYPES = frozenset({"anomaly", "duplicate_payment"})
CASE_ACTIONABILITY = frozenset({"actionable", "not_actionable", "needs_more_info"})
CASE_FINDING_VERDICTS = frozenset({"confirmed_duplicate", "legitimate_payment"})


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
        CREATE TABLE IF NOT EXISTS investigation_cases (
            case_id TEXT PRIMARY KEY,
            transaction_id TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL DEFAULT 'anomaly',
            source_key TEXT NOT NULL DEFAULT '',
            actionability TEXT CHECK (
                actionability IS NULL OR actionability IN (
                    'actionable', 'not_actionable', 'needs_more_info'
                )
            ),
            finding_verdict TEXT CHECK (
                finding_verdict IS NULL OR finding_verdict IN (
                    'confirmed_duplicate', 'legitimate_payment'
                )
            ),
            status TEXT NOT NULL CHECK (
                status IN ('new', 'under_review', 'escalated', 'resolved', 'dismissed')
            ),
            assigned_to TEXT,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_investigation_cases_status_updated
            ON investigation_cases(status, updated_at DESC);
        CREATE TABLE IF NOT EXISTS case_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id TEXT NOT NULL REFERENCES investigation_cases(case_id),
            event_type TEXT NOT NULL,
            actor TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_case_events_case_created
            ON case_events(case_id, created_at, event_id);
        CREATE TABLE IF NOT EXISTS case_investigations (
            run_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES investigation_cases(case_id),
            report_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_case_investigations_case_created
            ON case_investigations(case_id, created_at DESC);
        """
    )
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(investigation_cases)").fetchall()
    }
    if "source_type" not in columns:
        connection.execute(
            "ALTER TABLE investigation_cases ADD COLUMN source_type TEXT NOT NULL DEFAULT 'anomaly'"
        )
    if "source_key" not in columns:
        connection.execute(
            "ALTER TABLE investigation_cases ADD COLUMN source_key TEXT NOT NULL DEFAULT ''"
        )
    if "actionability" not in columns:
        connection.execute(
            """ALTER TABLE investigation_cases ADD COLUMN actionability TEXT
               CHECK (actionability IS NULL OR actionability IN
                 ('actionable', 'not_actionable', 'needs_more_info'))"""
        )
    if "finding_verdict" not in columns:
        connection.execute(
            """ALTER TABLE investigation_cases ADD COLUMN finding_verdict TEXT
               CHECK (finding_verdict IS NULL OR finding_verdict IN
                 ('confirmed_duplicate', 'legitimate_payment'))"""
        )
    connection.execute(
        """UPDATE investigation_cases SET source_key = transaction_id
           WHERE source_key = ''"""
    )
    connection.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS ix_investigation_cases_source
           ON investigation_cases(source_type, source_key)"""
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _case_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "transaction_id": row["transaction_id"],
        "source_type": row["source_type"],
        "source_key": row["source_key"],
        "actionability": row["actionability"],
        "finding_verdict": row["finding_verdict"],
        "status": row["status"],
        "assigned_to": row["assigned_to"],
        "evidence": json.loads(row["evidence_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _append_event(
    connection: sqlite3.Connection,
    case_id: str,
    event_type: str,
    details: dict[str, Any],
    actor: str,
    created_at: str,
) -> None:
    connection.execute(
        """INSERT INTO case_events(case_id, event_type, actor, details_json, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (case_id, event_type, actor, json.dumps(details, ensure_ascii=True), created_at),
    )


def list_cases(
    db_path: str | Path = CASE_DB_PATH,
    *,
    status: str | None = None,
) -> list[dict[str, Any]]:
    if status is not None and status not in CASE_STATUSES:
        raise ValueError("Unsupported case status.")
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        if status is None:
            rows = connection.execute(
                "SELECT * FROM investigation_cases ORDER BY updated_at DESC, case_id"
            ).fetchall()
        else:
            rows = connection.execute(
                """SELECT * FROM investigation_cases
                   WHERE status = ? ORDER BY updated_at DESC, case_id""",
                (status,),
            ).fetchall()
    return [_case_from_row(row) for row in rows]


def create_case(
    transaction_id: str,
    evidence: dict[str, Any],
    db_path: str | Path = CASE_DB_PATH,
    *,
    actor: str = "Local analyst",
) -> tuple[dict[str, Any], bool]:
    if not transaction_id.strip() or evidence.get("transaction_id") != transaction_id:
        raise ValueError("Case evidence must match the transaction ID.")
    source_evidence = dict(evidence)
    source_evidence.update({"source_type": "anomaly", "source_key": transaction_id})
    return create_case_for_source(
        "anomaly",
        transaction_id,
        source_evidence,
        db_path,
        transaction_id=transaction_id,
        actor=actor,
    )


def create_case_for_source(
    source_type: str,
    source_key: str,
    evidence: dict[str, Any],
    db_path: str | Path = CASE_DB_PATH,
    *,
    transaction_id: str | None = None,
    actor: str = "Local analyst",
) -> tuple[dict[str, Any], bool]:
    if source_type not in CASE_SOURCE_TYPES:
        raise ValueError("Unsupported case source type.")
    if not source_key.strip():
        raise ValueError("Case source key must not be blank.")
    if (
        evidence.get("source_type") != source_type
        or evidence.get("source_key") != source_key
    ):
        raise ValueError("Case evidence must match the case source.")
    if source_type == "anomaly" and evidence.get("transaction_id") != source_key:
        raise ValueError("Anomaly case evidence must match the transaction ID.")
    transaction_id = transaction_id or f"{source_type}:{source_key}"
    case_id = str(uuid.uuid4())
    created_at = _now()
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            inserted = connection.execute(
                """INSERT OR IGNORE INTO investigation_cases
                   (case_id, transaction_id, source_type, source_key, status, assigned_to,
                    evidence_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'new', NULL, ?, ?, ?)""",
                (
                    case_id,
                    transaction_id,
                    source_type,
                    source_key,
                    json.dumps(evidence, ensure_ascii=True),
                    created_at,
                    created_at,
                ),
            ).rowcount
            if inserted:
                _append_event(
                    connection,
                    case_id,
                    "case_created",
                    {
                        "transaction_id": transaction_id,
                        "source_type": source_type,
                        "source_key": source_key,
                        "status": "new",
                    },
                    actor,
                    created_at,
                )
                row = connection.execute(
                    "SELECT * FROM investigation_cases WHERE case_id = ?", (case_id,)
                ).fetchone()
                return _case_from_row(row), True
            row = connection.execute(
                """SELECT * FROM investigation_cases
                   WHERE source_type = ? AND source_key = ?""",
                (source_type, source_key),
            ).fetchone()
            if row is None:
                raise ValueError("Transaction identifier is already used by another case.")
            return _case_from_row(row), False


def get_case(
    case_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        row = connection.execute(
            "SELECT * FROM investigation_cases WHERE case_id = ?", (case_id,)
        ).fetchone()
        if row is None:
            return None
        case = _case_from_row(row)
        events = connection.execute(
            """SELECT event_id, event_type, actor, details_json, created_at
               FROM case_events WHERE case_id = ? ORDER BY event_id""",
            (case_id,),
        ).fetchall()
    case["events"] = [
        {
            "event_id": event["event_id"],
            "event_type": event["event_type"],
            "actor": event["actor"],
            "details": json.loads(event["details_json"]),
            "created_at": event["created_at"],
        }
        for event in events
    ]
    return case


def update_case(
    case_id: str,
    db_path: str | Path = CASE_DB_PATH,
    *,
    status: str | None = None,
    assigned_to: str | None = None,
    update_assignee: bool = False,
    actionability: str | None = None,
    update_actionability: bool = False,
    finding_verdict: str | None = None,
    update_finding_verdict: bool = False,
    comment: str | None = None,
    actor: str = "Local analyst",
) -> dict[str, Any] | None:
    if status is not None and status not in CASE_STATUSES:
        raise ValueError("Unsupported case status.")
    if actionability is not None and actionability not in CASE_ACTIONABILITY:
        raise ValueError("Unsupported actionability label.")
    if finding_verdict is not None and finding_verdict not in CASE_FINDING_VERDICTS:
        raise ValueError("Unsupported duplicate finding verdict.")
    note = comment.strip() if comment else None
    if status in FINAL_CASE_STATUSES and not note:
        raise ValueError("A decision note is required to resolve or dismiss a case.")

    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            row = connection.execute(
                "SELECT * FROM investigation_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                return None

            current = _case_from_row(row)
            now = _now()
            changed = False
            if status is not None and status != current["status"]:
                connection.execute(
                    "UPDATE investigation_cases SET status = ? WHERE case_id = ?",
                    (status, case_id),
                )
                _append_event(
                    connection,
                    case_id,
                    "status_changed",
                    {"from": current["status"], "to": status, "comment": note},
                    actor,
                    now,
                )
                changed = True

            if update_assignee and assigned_to != current["assigned_to"]:
                connection.execute(
                    "UPDATE investigation_cases SET assigned_to = ? WHERE case_id = ?",
                    (assigned_to, case_id),
                )
                _append_event(
                    connection,
                    case_id,
                    "assignment_changed",
                    {"from": current["assigned_to"], "to": assigned_to},
                    actor,
                    now,
                )
                changed = True

            if update_actionability and actionability != current["actionability"]:
                connection.execute(
                    "UPDATE investigation_cases SET actionability = ? WHERE case_id = ?",
                    (actionability, case_id),
                )
                _append_event(
                    connection,
                    case_id,
                    "actionability_changed",
                    {"from": current["actionability"], "to": actionability},
                    actor,
                    now,
                )
                changed = True

            if update_finding_verdict and finding_verdict != current["finding_verdict"]:
                if current["source_type"] != "duplicate_payment" and finding_verdict is not None:
                    raise ValueError("A duplicate finding verdict is only valid for AP duplicate cases.")
                connection.execute(
                    "UPDATE investigation_cases SET finding_verdict = ? WHERE case_id = ?",
                    (finding_verdict, case_id),
                )
                _append_event(
                    connection,
                    case_id,
                    "finding_verdict_changed",
                    {"from": current["finding_verdict"], "to": finding_verdict},
                    actor,
                    now,
                )
                changed = True

            if note and (status is None or status == current["status"]):
                _append_event(connection, case_id, "comment_added", {"comment": note}, actor, now)
                changed = True

            if changed:
                connection.execute(
                    "UPDATE investigation_cases SET updated_at = ? WHERE case_id = ?",
                    (now, case_id),
                )
            updated = connection.execute(
                "SELECT * FROM investigation_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            return _case_from_row(updated)


def get_case_workflow_metrics(db_path: str | Path = CASE_DB_PATH) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        cases = connection.execute(
            """SELECT case_id, source_type, status, actionability, finding_verdict, created_at
               FROM investigation_cases"""
        ).fetchall()
        status_events = connection.execute(
            """SELECT case_id, details_json, created_at FROM case_events
               WHERE event_type = 'status_changed' ORDER BY event_id"""
        ).fetchall()

    total = len(cases)
    closed = sum(row["status"] in FINAL_CASE_STATUSES for row in cases)
    action_counts = {
        label: sum(row["actionability"] == label for row in cases)
        for label in sorted(CASE_ACTIONABILITY)
    }
    decisive_count = action_counts["actionable"] + action_counts["not_actionable"]
    duplicate_cases = [
        row for row in cases
        if row["source_type"] == "duplicate_payment"
        and row["finding_verdict"] in CASE_FINDING_VERDICTS
    ]
    confirmed = sum(row["finding_verdict"] == "confirmed_duplicate" for row in duplicate_cases)
    legitimate = sum(row["finding_verdict"] == "legitimate_payment" for row in duplicate_cases)

    final_times: dict[str, str] = {}
    for event in status_events:
        details = json.loads(event["details_json"])
        if details.get("to") in FINAL_CASE_STATUSES:
            final_times[event["case_id"]] = event["created_at"]
        elif details.get("from") in FINAL_CASE_STATUSES:
            final_times.pop(event["case_id"], None)

    durations: list[float] = []
    for row in cases:
        final_time = final_times.get(row["case_id"])
        if row["status"] not in FINAL_CASE_STATUSES or final_time is None:
            continue
        try:
            start = datetime.fromisoformat(row["created_at"])
            end = datetime.fromisoformat(final_time)
        except ValueError:
            continue
        duration_hours = (end - start).total_seconds() / 3600
        if duration_hours >= 0:
            durations.append(duration_hours)

    return {
        "total_cases": total,
        "open_cases": total - closed,
        "closed_cases": closed,
        "closure_rate": round(closed / total * 100, 1) if total else None,
        "actionability": {
            "rated_cases": sum(action_counts.values()),
            "actionable_cases": action_counts["actionable"],
            "not_actionable_cases": action_counts["not_actionable"],
            "needs_more_info_cases": action_counts["needs_more_info"],
            "decisive_ratings": decisive_count,
            "actionable_rate": (
                round(action_counts["actionable"] / decisive_count * 100, 1)
                if decisive_count else None
            ),
        },
        "duplicate_review": {
            "reviewed_candidates": len(duplicate_cases),
            "confirmed_duplicates": confirmed,
            "legitimate_payments": legitimate,
            "precision_among_reviewed_candidates": (
                round(confirmed / len(duplicate_cases) * 100, 1)
                if duplicate_cases else None
            ),
            "recall": None,
            "recall_limitation": (
                "Recall needs labels for non-candidate payments; this review workflow only labels flagged candidates."
            ),
        },
        "resolution_time": {
            "sample_count": len(durations),
            "average_hours": round(sum(durations) / len(durations), 2) if durations else None,
        },
        "report_time_saved_minutes": None,
        "report_time_saved_limitation": (
            "Not measured; a manual baseline is needed before estimating time saved."
        ),
    }


def record_case_investigation(
    case_id: str,
    report: dict[str, Any],
    db_path: str | Path = CASE_DB_PATH,
    *,
    actor: str = "Local investigation workflow",
) -> dict[str, Any] | None:
    run_id = str(uuid.uuid4())
    created_at = _now()
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            exists = connection.execute(
                "SELECT 1 FROM investigation_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if exists is None:
                return None
            connection.execute(
                """INSERT INTO case_investigations(run_id, case_id, report_json, created_at)
                   VALUES (?, ?, ?, ?)""",
                (run_id, case_id, json.dumps(report, ensure_ascii=True), created_at),
            )
            _append_event(
                connection,
                case_id,
                "investigation_generated",
                {
                    "run_id": run_id,
                    "execution_status": report.get("execution_status", "completed"),
                    "finding_count": len(report.get("findings", [])),
                    "document_passage_count": len(report.get("document_passages", [])),
                },
                actor,
                created_at,
            )
            connection.execute(
                "UPDATE investigation_cases SET updated_at = ? WHERE case_id = ?",
                (created_at, case_id),
            )
    return {"run_id": run_id, "created_at": created_at, "report": report}


def get_latest_case_investigation(
    case_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        row = connection.execute(
            """SELECT run_id, report_json, created_at FROM case_investigations
               WHERE case_id = ? ORDER BY created_at DESC, run_id DESC LIMIT 1""",
            (case_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "run_id": row["run_id"],
        "created_at": row["created_at"],
        "report": json.loads(row["report_json"]),
    }


def append_case_comment(
    case_id: str,
    comment: str,
    db_path: str | Path = CASE_DB_PATH,
    *,
    actor: str = "Local analyst",
) -> dict[str, Any] | None:
    note = comment.strip()
    if not note:
        raise ValueError("A non-empty comment is required.")
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            row = connection.execute(
                "SELECT * FROM investigation_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                return None
            now = _now()
            _append_event(connection, case_id, "comment_added", {"comment": note}, actor, now)
            connection.execute(
                "UPDATE investigation_cases SET updated_at = ? WHERE case_id = ?",
                (now, case_id),
            )
            updated = connection.execute(
                "SELECT * FROM investigation_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            return _case_from_row(updated)
