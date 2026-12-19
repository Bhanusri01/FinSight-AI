import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.api.main import app
from src.agents.case_investigator import CaseInvestigator

client = TestClient(app)


def _text_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=250, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 12 100 Td ({text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_health_reports_local_api_ready():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("endpoint", [
    "/api/research/query",
    "/api/documents/search",
    "/api/sql/query",
])
def test_question_endpoints_reject_whitespace(endpoint):
    response = client.post(endpoint, json={"question": "   "})

    assert response.status_code == 422


def test_overview_serializes_database_records(monkeypatch):
    monkeypatch.setattr("src.api.main.load_dashboard_data", lambda: {
        "counts": {"transaction_count": 1, "payment_amount": 125.5, "vendor_count": 1, "payment_count": 1},
        "cash": pd.DataFrame([{"month": "2026-01", "closing_balance": 125.5}]),
        "transactions": pd.DataFrame([{"currency": "USD", "amount_total": 125.5}]),
        "statuses": pd.DataFrame([{"status": "COMPLETED", "record_count": 1}]),
        "payment_trend": pd.DataFrame([{"month": "2026-01", "payment_status": "PAID", "amount_total": 125.5}]),
    })
    monkeypatch.setattr("src.api.main.load_anomaly_outputs", lambda: (
        pd.DataFrame({"predicted_anomaly": [False]}), {"model_version": "test-model"},
    ))

    response = client.get("/api/overview")

    assert response.status_code == 200
    payload = response.json()
    assert payload["counts"]["transaction_count"] == 1
    assert payload["cash"][0]["month"] == "2026-01"
    assert payload["anomalies"] == {"scored": 1, "flagged": 0, "model_version": "test-model"}


def test_anomaly_endpoint_applies_filters_and_pagination(monkeypatch):
    predictions = pd.DataFrame([
        {"transaction_id": "txn-1", "vendor_id": "v-1", "amount": 100.0,
         "predicted_anomaly": True, "anomaly_score": 0.8},
        {"transaction_id": "txn-2", "vendor_id": "v-2", "amount": 200.0,
         "predicted_anomaly": False, "anomaly_score": 0.1},
    ])
    monkeypatch.setattr("src.api.main.load_anomaly_outputs", lambda: (predictions, {}))

    response = client.get("/api/anomalies?limit=1&flagged_only=true&vendor_id=v-1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["filtered"] == 1
    assert [item["transaction_id"] for item in payload["items"]] == ["txn-1"]


def test_anomaly_endpoint_rejects_reversed_amount_range():
    response = client.get("/api/anomalies?minimum_amount=200&maximum_amount=100")

    assert response.status_code == 422
    assert response.json()["detail"] == "minimum_amount cannot exceed maximum_amount."


def test_case_api_creates_only_saved_flagged_transactions_and_records_decisions(monkeypatch, tmp_path):
    predictions = pd.DataFrame([
        {
            "transaction_id": "txn-flagged",
            "vendor_id": "vendor-1",
            "transaction_date": "2026-01-02",
            "transaction_type": "OUTFLOW",
            "amount": 1250.5,
            "currency": "INR",
            "status": "COMPLETED",
            "predicted_anomaly": True,
            "anomaly_score": 0.91,
            "is_anomaly": True,
        },
        {
            "transaction_id": "txn-normal",
            "vendor_id": "vendor-2",
            "amount": 100.0,
            "predicted_anomaly": False,
            "anomaly_score": 0.1,
        },
    ])
    monkeypatch.setattr("src.api.main.load_anomaly_outputs", lambda: (
        predictions, {"model_version": "test-model"},
    ))
    monkeypatch.setattr("src.api.main.CASE_DB_PATH", tmp_path / "cases.db")

    created_response = client.post("/api/cases", json={"transaction_id": "txn-flagged"})

    assert created_response.status_code == 201
    created = created_response.json()["case"]
    assert created["status"] == "new"
    assert created["evidence"]["model_version"] == "test-model"
    assert "is_anomaly" not in created["evidence"]

    repeated_response = client.post("/api/cases", json={"transaction_id": "txn-flagged"})
    assert repeated_response.status_code == 200
    assert repeated_response.json()["case"]["case_id"] == created["case_id"]

    unflagged_response = client.post("/api/cases", json={"transaction_id": "txn-normal"})
    assert unflagged_response.status_code == 404

    missing_reason = client.patch(
        f"/api/cases/{created['case_id']}", json={"status": "dismissed"}
    )
    assert missing_reason.status_code == 422

    reviewed = client.patch(
        f"/api/cases/{created['case_id']}",
        json={
            "status": "under_review",
            "assigned_to": "Reviewer A",
            "comment": "Reviewing vendor history.",
        },
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["assigned_to"] == "Reviewer A"

    resolved = client.patch(
        f"/api/cases/{created['case_id']}",
        json={"status": "resolved", "comment": "Evidence reviewed."},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert [event["event_type"] for event in resolved.json()["events"]] == [
        "case_created",
        "status_changed",
        "assignment_changed",
        "status_changed",
    ]


def test_ap_duplicate_candidate_flows_into_shared_case_queue(monkeypatch, tmp_path):
    monkeypatch.setattr("src.api.main.CASE_DB_PATH", tmp_path / "cases.db")
    csv_content = """payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status
PAY-1,V-1,INV-1,2026-02-01,2026-02-10,250.00,INR,PAID
PAY-2,V-1,INV-1,2026-02-01,2026-02-12,250.00,INR,PAID
"""

    imported = client.post(
        "/api/ap-payments/import",
        json={"filename": "payments.csv", "csv_content": csv_content},
    )
    assert imported.status_code == 200
    batch = imported.json()["import"]
    assert batch["row_count"] == 2
    assert batch["duplicate_group_count"] == 1

    candidates = client.get("/api/ap-payments/duplicates").json()
    assert len(candidates["duplicate_groups"]) == 1
    candidate = candidates["duplicate_groups"][0]

    created_response = client.post(
        "/api/cases/duplicate-payment",
        json={"batch_id": batch["batch_id"], "duplicate_id": candidate["duplicate_id"]},
    )
    assert created_response.status_code == 201
    case = created_response.json()["case"]
    assert case["source_type"] == "duplicate_payment"
    assert case["source_key"] == candidate["duplicate_id"]
    assert case["evidence"]["payments"][0]["payment_id"] == "PAY-1"

    repeated = client.post(
        "/api/cases/duplicate-payment",
        json={"batch_id": batch["batch_id"], "duplicate_id": candidate["duplicate_id"]},
    )
    assert repeated.status_code == 200
    assert repeated.json()["case"]["case_id"] == case["case_id"]
    assert len(client.get("/api/cases").json()["cases"]) == 1

    investigation = client.post(f"/api/cases/{case['case_id']}/investigate")
    assert investigation.status_code == 200
    report = investigation.json()["investigation"]["report"]
    assert report["execution_trace"]["agent_status"]["ap_evidence_agent"] == "succeeded"
    assert report["warnings"]

    updated = client.patch(
        f"/api/cases/{case['case_id']}",
        json={
            "actionability": "actionable",
            "finding_verdict": "confirmed_duplicate",
            "comment": "Reviewed both payment references.",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["actionability"] == "actionable"

    metrics = client.get("/api/metrics/cases").json()
    assert metrics["actionability"]["actionable_rate"] == 100.0
    assert metrics["duplicate_review"]["precision_among_reviewed_candidates"] == 100.0
    assert metrics["duplicate_review"]["recall"] is None


def test_ap_anomaly_signal_can_become_an_idempotent_review_case(monkeypatch, tmp_path):
    monkeypatch.setattr("src.api.main.CASE_DB_PATH", tmp_path / "cases.db")
    csv_content = """payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status
PAY-1,V-1,INV-1,2026-02-01,2026-02-10,250.00,INR,PAID
"""
    imported = client.post(
        "/api/ap-payments/import",
        json={"filename": "payments.csv", "csv_content": csv_content},
    ).json()["import"]
    screen = {
        "status": "scored",
        "batch_id": imported["batch_id"],
        "row_count": 100,
        "flagged_count": 1,
        "model_version": "ap-isolation-forest-v1",
        "contamination": 0.05,
        "caveat": "Demo signal only.",
        "findings": [{
            "payment_id": "PAY-1",
            "vendor_id": "V-1",
            "invoice_number": "INV-1",
            "amount": 250.0,
            "currency": "INR",
            "payment_status": "PAID",
            "anomaly_score": 0.8,
            "explanation": "Review this amount.",
        }],
    }
    monkeypatch.setattr("src.api.main.score_ap_payment_batch", lambda *_args: screen)

    fetched = client.get(f"/api/ap-payments/{imported['batch_id']}/anomalies")
    created = client.post(
        "/api/cases/ap-anomaly",
        json={"batch_id": imported["batch_id"], "payment_id": "PAY-1"},
    )
    repeated = client.post(
        "/api/cases/ap-anomaly",
        json={"batch_id": imported["batch_id"], "payment_id": "PAY-1"},
    )
    missing = client.post(
        "/api/cases/ap-anomaly",
        json={"batch_id": imported["batch_id"], "payment_id": "PAY-MISSING"},
    )

    assert fetched.status_code == 200
    assert fetched.json()["flagged_count"] == 1
    assert created.status_code == 201
    case = created.json()["case"]
    assert case["source_type"] == "anomaly"
    assert case["evidence"]["payment_id"] == "PAY-1"
    assert case["evidence"]["import_batch_id"] == imported["batch_id"]
    assert repeated.status_code == 200
    assert repeated.json()["case"]["case_id"] == case["case_id"]
    assert missing.status_code == 404


def test_case_pdf_upload_is_local_and_investigation_returns_page_references(
    monkeypatch, tmp_path
):
    monkeypatch.setattr("src.api.main.CASE_DB_PATH", tmp_path / "cases.db")
    predictions = pd.DataFrame([{
        "transaction_id": "txn-doc",
        "vendor_id": "vendor-doc",
        "amount": 250.0,
        "currency": "INR",
        "predicted_anomaly": True,
        "anomaly_score": 0.9,
    }])
    monkeypatch.setattr("src.api.main.load_anomaly_outputs", lambda: (predictions, {}))
    created = client.post("/api/cases", json={"transaction_id": "txn-doc"})
    assert created.status_code == 201
    case_id = created.json()["case"]["case_id"]

    uploaded = client.post(
        f"/api/cases/{case_id}/documents",
        files={"file": ("invoice.pdf", _text_pdf("txn-doc vendor-doc invoice review"), "application/pdf")},
    )
    assert uploaded.status_code == 200
    assert uploaded.json()["created"]
    monkeypatch.setattr(
        "src.api.main._case_investigator",
        lambda db_path: CaseInvestigator(
            db_path,
            document_retriever=lambda _case_id, pages, _question, _identifiers: [{
                "source": pages[0]["filename"],
                "page": pages[0]["page_number"],
                "similarity": 0.9,
                "matched_identifiers": ["txn-doc"],
                "matched_topics": ["invoice"],
                "excerpt": pages[0]["text"],
            }],
        ),
    )

    investigation = client.post(f"/api/cases/{case_id}/investigate")
    report = investigation.json()["investigation"]["report"]
    assert [(item["source"], item["page"]) for item in report["document_passages"]] == [
        ("invoice.pdf", 1)
    ]

    detail = client.get(f"/api/cases/{case_id}").json()
    assert len(detail["documents"]) == 1
    assert detail["latest_investigation"]["report"]["summary"] == report["summary"]

    document_id = detail["documents"][0]["document_id"]
    removed = client.delete(f"/api/cases/{case_id}/documents/{document_id}")
    assert removed.status_code == 200
    final_detail = client.get(f"/api/cases/{case_id}").json()
    assert final_detail["documents"] == []
    assert [event["event_type"] for event in final_detail["events"]][-2:] == [
        "investigation_generated",
        "document_removed",
    ]


def test_ap_import_api_returns_validation_errors(monkeypatch, tmp_path):
    monkeypatch.setattr("src.api.main.CASE_DB_PATH", tmp_path / "cases.db")

    response = client.post(
        "/api/ap-payments/import",
        json={"filename": "payments.csv", "csv_content": "payment_id,vendor_id\nPAY-1,V-1\n"},
    )

    assert response.status_code == 422
    assert "headers must match" in response.json()["detail"]


@pytest.mark.parametrize("method", ["PATCH", "DELETE"])
def test_case_updates_are_allowed_by_local_frontend_cors(method):
    response = client.options(
        "/api/cases/example",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert method in response.headers["access-control-allow-methods"]


def test_knowledge_graph_returns_not_found_for_unknown_vendor(monkeypatch):
    def missing_vendor(_vendor_id):
        raise ValueError("Vendor was not found in the financial database.")

    monkeypatch.setattr("src.api.main.build_vendor_knowledge_graph", missing_vendor)

    response = client.get("/api/knowledge-graph/unknown")

    assert response.status_code == 404
    assert response.json()["detail"] == "Vendor was not found in the financial database."
