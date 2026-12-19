import json
import sqlite3

import pytest

from src.case_management import (
    append_case_comment,
    create_case,
    create_case_for_source,
    get_case_workflow_metrics,
    get_case,
    get_latest_case_investigation,
    list_cases,
    record_case_investigation,
    update_case,
)


def test_case_creation_is_idempotent_and_preserves_audit_history(tmp_path):
    database = tmp_path / "cases.db"
    evidence = {"transaction_id": "T-100", "anomaly_score": 0.91}

    created, was_created = create_case("T-100", evidence, database)
    repeated, was_created_again = create_case("T-100", evidence, database)

    assert was_created
    assert not was_created_again
    assert repeated["case_id"] == created["case_id"]
    assert len(list_cases(database)) == 1
    detail = get_case(created["case_id"], database)
    assert detail is not None
    assert [event["event_type"] for event in detail["events"]] == ["case_created"]


def test_case_updates_require_decision_reason_and_append_events(tmp_path):
    database = tmp_path / "cases.db"
    created, _ = create_case(
        "T-200", {"transaction_id": "T-200", "anomaly_score": 0.88}, database
    )

    with pytest.raises(ValueError, match="decision note is required"):
        update_case(created["case_id"], database, status="dismissed")

    updated = update_case(
        created["case_id"],
        database,
        status="under_review",
        assigned_to="Reviewer A",
        update_assignee=True,
        comment="Checking the vendor history.",
    )
    assert updated is not None
    assert updated["status"] == "under_review"
    assert updated["assigned_to"] == "Reviewer A"

    final = update_case(
        created["case_id"],
        database,
        status="resolved",
        comment="Reviewed; no further action required.",
    )
    assert final is not None
    assert final["status"] == "resolved"

    detail = get_case(created["case_id"], database)
    assert detail is not None
    assert [event["event_type"] for event in detail["events"]] == [
        "case_created",
        "status_changed",
        "assignment_changed",
        "status_changed",
    ]
    assert detail["events"][-1]["details"]["comment"] == "Reviewed; no further action required."


def test_case_comments_and_status_filters_are_persisted(tmp_path):
    database = tmp_path / "cases.db"
    first, _ = create_case("T-300", {"transaction_id": "T-300"}, database)
    second, _ = create_case("T-301", {"transaction_id": "T-301"}, database)

    comment_result = update_case(
        first["case_id"], database, comment="Needs more supporting evidence."
    )

    assert comment_result is not None
    assert len(list_cases(database, status="new")) == 2
    detail = get_case(first["case_id"], database)
    assert detail is not None
    assert detail["events"][-1]["details"]["comment"] == "Needs more supporting evidence."

    appended = append_case_comment(second["case_id"], "Please review the source record.", database)
    assert appended is not None
    assert appended["status"] == "new"


def test_case_store_migrates_existing_anomaly_cases_without_losing_them(tmp_path):
    database = tmp_path / "legacy-cases.db"
    connection = sqlite3.connect(database)
    connection.execute(
        """CREATE TABLE investigation_cases (
            case_id TEXT PRIMARY KEY,
            transaction_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL,
            assigned_to TEXT,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )"""
    )
    connection.execute(
        """INSERT INTO investigation_cases VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            "case-legacy",
            "txn-legacy",
            "new",
            None,
            json.dumps({"transaction_id": "txn-legacy"}),
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
        ),
    )
    connection.commit()
    connection.close()

    migrated = list_cases(database)

    assert len(migrated) == 1
    assert migrated[0]["transaction_id"] == "txn-legacy"
    assert migrated[0]["source_type"] == "anomaly"
    assert migrated[0]["source_key"] == "txn-legacy"


def test_duplicate_payment_cases_are_idempotent_by_source_identity(tmp_path):
    database = tmp_path / "cases.db"
    evidence = {
        "source_type": "duplicate_payment",
        "source_key": "DP-0123456789abcdef",
        "payments": [{"payment_id": "PAY-1"}, {"payment_id": "PAY-2"}],
    }

    first, created = create_case_for_source(
        "duplicate_payment",
        "DP-0123456789abcdef",
        evidence,
        database,
        transaction_id="duplicate_payment:batch:DP-0123456789abcdef",
    )
    repeated, repeated_created = create_case_for_source(
        "duplicate_payment",
        "DP-0123456789abcdef",
        evidence,
        database,
        transaction_id="duplicate_payment:batch:DP-0123456789abcdef",
    )

    assert created
    assert not repeated_created
    assert repeated["case_id"] == first["case_id"]
    assert first["source_type"] == "duplicate_payment"
    assert first["source_key"] == "DP-0123456789abcdef"
    detail = get_case(first["case_id"], database)
    assert detail is not None
    assert detail["events"][0]["details"]["source_type"] == "duplicate_payment"


def test_review_labels_drive_metrics_without_inventing_recall_or_time_saved(tmp_path):
    database = tmp_path / "cases.db"
    case, _ = create_case_for_source(
        "duplicate_payment",
        "DP-0123456789abcdef",
        {
            "source_type": "duplicate_payment",
            "source_key": "DP-0123456789abcdef",
        },
        database,
    )

    updated = update_case(
        case["case_id"],
        database,
        actionability="actionable",
        update_actionability=True,
        finding_verdict="confirmed_duplicate",
        update_finding_verdict=True,
    )
    assert updated is not None
    assert updated["actionability"] == "actionable"

    metrics = get_case_workflow_metrics(database)

    assert metrics["actionability"]["rated_cases"] == 1
    assert metrics["actionability"]["actionable_rate"] == 100.0
    assert metrics["duplicate_review"]["precision_among_reviewed_candidates"] == 100.0
    assert metrics["duplicate_review"]["recall"] is None
    assert metrics["report_time_saved_minutes"] is None


def test_case_investigation_reports_are_saved_and_returned_latest_first(tmp_path):
    database = tmp_path / "cases.db"
    case, _ = create_case("T-500", {"transaction_id": "T-500"}, database)
    report = {
        "summary": "A local evidence summary.",
        "findings": [{"kind": "model_screening_signal"}],
        "document_passages": [],
        "execution_status": "completed",
    }

    saved = record_case_investigation(case["case_id"], report, database)
    latest = get_latest_case_investigation(case["case_id"], database)
    detail = get_case(case["case_id"], database)

    assert saved is not None
    assert latest is not None
    assert latest["run_id"] == saved["run_id"]
    assert latest["report"] == report
    assert detail is not None
    assert detail["events"][-1]["event_type"] == "investigation_generated"
