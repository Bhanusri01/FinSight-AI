from pathlib import Path

import numpy as np

from src.ap_anomaly import score_ap_payment_batch
from src.agents.case_investigator import _retrieve_case_passages
from src.ap_case_sql import run_ap_case_sql
from src.ap_payments import import_ap_payments
from src.rag.chunking import TextChunk
from src.rag.vector_store import VectorStore
from src.text_to_sql.sql_generator import SQLGenerator
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline


def _sample_csv() -> tuple[str, str]:
    path = (
        Path(__file__).resolve().parents[1]
        / "web"
        / "public"
        / "samples"
        / "ap_payment_snapshot.csv"
    )
    return path.name, path.read_text(encoding="utf-8")


def test_ap_anomaly_screen_scores_demo_snapshot_and_discloses_limitations(tmp_path):
    filename, content = _sample_csv()
    database = tmp_path / "cases.db"
    imported = import_ap_payments(content, filename, database)

    result = score_ap_payment_batch(imported["batch_id"], database)

    assert result["status"] == "scored"
    assert result["row_count"] == 10_000
    assert result["flagged_count"] > 0
    assert result["model_version"] == "ap-isolation-forest-v1"
    assert "same uploaded snapshot" in result["caveat"]
    assert all("is_anomaly" not in finding for finding in result["findings"])


def test_ap_anomaly_screen_does_not_fit_on_tiny_snapshots(tmp_path):
    database = tmp_path / "cases.db"
    content = (
        "payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status\n"
        "PAY-1,V-1,INV-1,2026-02-01,2026-02-10,250.00,INR,PAID\n"
        "PAY-2,V-2,INV-2,2026-02-02,2026-02-11,500.00,INR,PAID\n"
    )
    imported = import_ap_payments(content, "small.csv", database)

    result = score_ap_payment_batch(imported["batch_id"], database)

    assert result["status"] == "insufficient_data"
    assert result["flagged_count"] == 0


def test_ap_sql_runs_only_against_selected_snapshot_and_removes_temp_database(
    monkeypatch, tmp_path
):
    database = tmp_path / "cases.db"
    first_content = (
        "payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status\n"
        "PAY-1,V-1,INV-1,2026-02-01,2026-02-10,250.00,INR,PAID\n"
        "PAY-2,V-1,INV-1,2026-02-01,2026-02-12,250.00,INR,PAID\n"
    )
    second_content = first_content.replace("PAY-1", "PAY-3").replace("PAY-2", "PAY-4")
    first = import_ap_payments(first_content, "first.csv", database)
    import_ap_payments(second_content, "second.csv", database)

    class Provider:
        def generate(self, _system_prompt, _user_prompt):
            return (
                '{"sql":"SELECT payment_id, vendor_id FROM ap_payment_records '
                'ORDER BY payment_id","parameters":{}}'
            )

    temporary_database_paths = []

    def pipeline_factory(db_path):
        temporary_database_paths.append(Path(db_path))
        return TextToSQLPipeline(
            db_path=Path(db_path),
            generator=SQLGenerator(Path(db_path), provider=Provider()),
        )

    monkeypatch.setattr("src.ap_case_sql.TextToSQLPipeline", pipeline_factory)

    result = run_ap_case_sql("Show this invoice's payment history.", first["batch_id"], database)

    assert result["execution_status"] == "succeeded"
    assert result["validation_status"] == "passed"
    assert result["result_rows"] == [
        {"payment_id": "PAY-1", "vendor_id": "V-1"},
        {"payment_id": "PAY-2", "vendor_id": "V-1"},
    ]
    assert result["scope"]["filename"] == "first.csv"
    assert len(temporary_database_paths) == 1
    assert not temporary_database_paths[0].exists()


def test_ap_rag_filters_retrieval_to_the_selected_cases_documents(tmp_path):
    class ConstantEmbedder:
        def encode(self, texts):
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def store_factory(collection_name):
        return VectorStore(
            persist_dir=tmp_path,
            embedder=ConstantEmbedder(),
            collection_name=collection_name,
        )

    store = store_factory("ap_case_documents")
    store.add_chunks([TextChunk(
        chunk_id="case-other:doc-other:other-policy.pdf:1:0",
        text="INV-041 VENDOR-1 duplicate invoice payment policy.",
        source="other-policy.pdf",
        page=1,
        document_id="case-other:doc-other",
        chunk_index=0,
    )])
    pages = [{
        "document_id": "doc-current",
        "filename": "current-policy.pdf",
        "page_number": 2,
        "text": "INV-041 VENDOR-1 duplicate invoice requires reviewer approval.",
    }]

    results = _retrieve_case_passages(
        "case-current",
        pages,
        "Which policy applies to this duplicate invoice?",
        "VENDOR-1 INV-041",
        vector_store_factory=store_factory,
    )

    assert [(item["source"], item["page"]) for item in results] == [
        ("current-policy.pdf", 2)
    ]
