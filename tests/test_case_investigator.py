from src.agents.case_investigator import (
    CaseInvestigator,
    DEFAULT_CASE_QUESTION,
    _generate_grounded_summary,
    _numeric_claims_grounded,
)


def test_numeric_grounding_accepts_equivalent_decimal_and_grouped_formats():
    assert _numeric_claims_grounded(
        "The payment was 37,650 INR, with a score of 0.7305 and median of 553.82.",
        '{"amount": 37650.0, "score": 0.7305255579692254, "median": 553.823}',
    )


def test_llm_summary_rejection_reports_missing_document_citation(monkeypatch):
    class FakeProvider:
        last_metrics = {}

        @staticmethod
        def complete(_system_prompt, _user_prompt):
            return "The payment should be checked against the policy."

    monkeypatch.setattr(
        "src.application_services.configure_llm",
        lambda: type("Config", (), {"available": True})(),
    )
    monkeypatch.setattr("src.llm.providers.create_text_provider", lambda _config: FakeProvider())

    result = _generate_grounded_summary({
        "document_passages": [{"source": "policy.pdf", "page": 1}],
    })

    assert result["status"] == "rejected"
    assert "no valid citation" in result["error"]


def test_case_graph_parallelizes_local_records_and_document_evidence():
    case = {
        "case_id": "case-1",
        "source_type": "duplicate_payment",
        "source_key": "DP-0123456789abcdef",
        "evidence": {
            "vendor_id": "VENDOR-1",
            "invoice_number": "INV-041",
            "invoice_date": "2026-02-01",
            "amount": "250.00",
            "currency": "INR",
            "payment_count": 2,
            "possible_duplicate_amount": "250.00",
            "interpretation": "Possible exact repeat.",
            "payments": [{"payment_id": "PAY-1"}, {"payment_id": "PAY-2"}],
            "rule_checks": [{"field": "amount", "matched": True, "value": "250.00"}],
            "vendor_history": {"record_count": 8},
            "same_invoice_records": [{"payment_id": "PAY-1"}, {"payment_id": "PAY-2"}],
        },
    }
    pages = [
        {
            "filename": "invoice-policy.pdf",
            "page_number": 2,
            "text": "INV-041 for VENDOR-1 was paid twice; policy requires invoice review.",
        },
        {
            "filename": "unrelated.pdf",
            "page_number": 1,
            "text": "Office hours and building access information.",
        },
    ]

    def retrieve(_case_id, case_pages, _question, _identifiers):
        return [{
            "source": "invoice-policy.pdf",
            "page": 2,
            "similarity": 0.81,
            "matched_identifiers": ["INV-041"],
            "matched_topics": ["invoice"],
            "excerpt": case_pages[0]["text"],
        }]

    report = CaseInvestigator(document_retriever=retrieve).run(case, pages)

    assert "INV-041" in report["summary"]
    assert report["findings"][0]["kind"] == "exact_match"
    assert [(item["source"], item["page"]) for item in report["document_passages"]] == [
        ("invoice-policy.pdf", 2)
    ]
    assert report["execution_trace"]["execution_status"] == "completed"
    assert report["execution_trace"]["agent_status"] == {
        "ap_evidence_agent": "succeeded",
        "ap_anomaly_agent": "skipped",
        "ap_sql_agent": "skipped",
        "ap_rag_agent": "succeeded",
        "evidence_verification": "succeeded",
        "llm_synthesis": "skipped",
        "investigation_report": "succeeded",
    }


def test_investigation_explains_when_a_case_has_no_documents():
    case = {
        "case_id": "case-2",
        "source_type": "anomaly",
        "source_key": "T-1",
        "evidence": {"transaction_id": "T-1", "anomaly_score": 0.9},
    }

    report = CaseInvestigator().run(case, [])

    assert report["document_passages"] == []
    assert any("No invoice or policy PDFs" in warning for warning in report["warnings"])
    assert "does not establish fraud" in report["summary"]


def test_case_graph_combines_ap_model_sql_rag_and_opted_in_summary():
    case = {
        "case_id": "case-ap",
        "source_type": "duplicate_payment",
        "source_key": "DP-0123456789abcdef",
        "evidence": {
            "import_batch_id": "batch-1",
            "vendor_id": "VENDOR-1",
            "invoice_number": "INV-041",
            "payments": [{"payment_id": "PAY-1"}, {"payment_id": "PAY-2"}],
        },
    }

    def anomaly_runner(_batch_id, _db_path):
        return {
            "status": "scored",
            "row_count": 100,
            "flagged_count": 5,
            "findings": [{
                "payment_id": "PAY-1",
                "vendor_id": "VENDOR-1",
                "amount": 250.0,
                "currency": "INR",
                "anomaly_score": 0.8,
            }],
            "caveat": "Demo signal only.",
        }

    def sql_runner(question, _batch_id, _db_path):
        assert "VENDOR-1" in question
        return {
            "execution_status": "succeeded",
            "validation_status": "passed",
            "result_rows": [{"payment_id": "PAY-1"}],
            "result_count": 1,
        }

    def retrieve(_case_id, _pages, _question, _identifiers):
        return [{
            "source": "policy.pdf",
            "page": 1,
            "similarity": 0.9,
            "matched_identifiers": ["INV-041"],
            "matched_topics": ["policy"],
            "excerpt": "Review a possible repeated invoice.",
        }]

    def summarize(evidence):
        assert evidence["sql_result"]["execution_status"] == "succeeded"
        assert evidence["document_passages"][0]["source"] == "policy.pdf"
        return {
            "status": "generated",
            "answer": "The AP records require review against the supplied policy.",
            "error": None,
            "metrics": {},
        }

    report = CaseInvestigator(
        db_path="case.db",
        anomaly_runner=anomaly_runner,
        sql_runner=sql_runner,
        document_retriever=retrieve,
        summary_provider=summarize,
    ).run(
        case,
        [],
        question=DEFAULT_CASE_QUESTION,
        allow_llm=True,
    )

    assert report["llm_summary"]["status"] == "generated"
    assert report["anomaly_analysis"]["flagged_count"] == 5
    assert report["anomaly_analysis"]["related_findings"][0]["payment_id"] == "PAY-1"
    assert report["sql_result"]["result_rows"] == [{"payment_id": "PAY-1"}]
    assert report["document_passages"][0]["source"] == "policy.pdf"
    assert report["execution_trace"]["agent_status"]["llm_synthesis"] == "succeeded"
