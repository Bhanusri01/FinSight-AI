"""Local-only HTTP API that exposes the existing FinSight Python services."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.database.knowledge_graph import build_vendor_knowledge_graph, graph_to_records
from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly
from src.application_services import (
    EVALUATION_DIR,
    get_retriever,
    llm_status,
    load_anomaly_outputs,
    load_dashboard_data,
    load_latest_evaluation_report,
    run_research_question,
    run_sql_question,
)
from src.case_management import (
    CASE_DB_PATH,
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
from src.ap_payments import (
    get_duplicate_group,
    import_ap_payments,
    list_ap_payment_imports,
    list_duplicate_groups,
)
from src.ap_anomaly import score_ap_payment_batch
from src.case_documents import (
    MAX_PDF_BYTES,
    add_case_pdf,
    delete_case_document,
    get_case_document_pages,
    list_case_documents,
)
from src.agents.case_investigator import CaseInvestigator, DEFAULT_CASE_QUESTION

app = FastAPI(
    title="FinSight AI local API",
    description="Local API for the FinSight React interface; Python models remain in-process.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must contain non-whitespace characters.")
        return question


class DocumentSearchRequest(QuestionRequest):
    generate_answer: bool = False


CaseStatus = Literal["new", "under_review", "escalated", "resolved", "dismissed"]


class CaseCreateRequest(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=100)

    @field_validator("transaction_id")
    @classmethod
    def transaction_id_must_not_be_blank(cls, value: str) -> str:
        transaction_id = value.strip()
        if not transaction_id:
            raise ValueError("Transaction ID must contain non-whitespace characters.")
        return transaction_id


class APPaymentImportRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=500)
    csv_content: str = Field(min_length=1, max_length=2_000_000)


class DuplicatePaymentCaseRequest(BaseModel):
    batch_id: str = Field(min_length=1, max_length=36)
    duplicate_id: str = Field(min_length=19, max_length=19, pattern=r"^DP-[0-9a-f]{16}$")


class APAnomalyCaseRequest(BaseModel):
    batch_id: str = Field(min_length=1, max_length=36)
    payment_id: str = Field(min_length=1, max_length=100)


class CaseUpdateRequest(BaseModel):
    status: CaseStatus | None = None
    actionability: Literal["actionable", "not_actionable", "needs_more_info"] | None = None
    finding_verdict: Literal["confirmed_duplicate", "legitimate_payment"] | None = None
    assigned_to: str | None = Field(default=None, max_length=100)
    comment: str | None = Field(default=None, max_length=2000)

    @field_validator("assigned_to")
    @classmethod
    def clean_assignee(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    @field_validator("comment")
    @classmethod
    def clean_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        comment = value.strip()
        if not comment:
            raise ValueError("Comment must contain non-whitespace characters.")
        return comment


class CaseCommentRequest(BaseModel):
    comment: str = Field(min_length=1, max_length=2000)

    @field_validator("comment")
    @classmethod
    def comment_must_not_be_blank(cls, value: str) -> str:
        comment = value.strip()
        if not comment:
            raise ValueError("Comment must contain non-whitespace characters.")
        return comment


class CaseInvestigationRequest(BaseModel):
    question: str = Field(default=DEFAULT_CASE_QUESTION, max_length=1000)
    allow_llm: bool = False

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Investigation question must contain non-whitespace characters.")
        return question


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert tabular data into JSON-safe records, including dates and nulls."""
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _saved_anomaly_evidence(transaction_id: str) -> dict[str, Any]:
    predictions, metadata = load_anomaly_outputs()
    if predictions.empty or "transaction_id" not in predictions or "predicted_anomaly" not in predictions:
        raise HTTPException(status_code=404, detail="Saved anomaly predictions are unavailable.")
    matches = predictions.loc[predictions["transaction_id"].astype(str) == transaction_id]
    if matches.empty or not bool(matches.iloc[0]["predicted_anomaly"]):
        raise HTTPException(
            status_code=404,
            detail="No saved potential-anomaly record was found for this transaction.",
        )
    record = _records(matches.iloc[[0]])[0]
    evidence_fields = (
        "transaction_id",
        "vendor_id",
        "transaction_date",
        "transaction_type",
        "amount",
        "currency",
        "status",
        "predicted_anomaly",
        "anomaly_score",
        "explanation",
        "vendor_history_median_amount",
        "vendor_history_transaction_count",
        "vendor_robust_amount_deviation",
        "global_robust_amount_deviation",
    )
    evidence = {key: record[key] for key in evidence_fields if key in record}
    evidence["model_version"] = metadata.get("model_version", "unavailable")
    evidence["interpretation"] = (
        "Potential anomaly flagged by the saved model; this is not confirmed fraud."
    )
    return evidence


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report that the local API process is responsive."""
    return {"status": "ok"}


@app.get("/api/status")
def status() -> dict[str, str | int | float | bool]:
    """Return provider availability and model names without credentials."""
    return llm_status()


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    """Return the existing local dashboard aggregates and saved anomaly summary."""
    data = load_dashboard_data()
    predictions, metadata = load_anomaly_outputs()
    flagged = 0
    if "predicted_anomaly" in predictions:
        flagged = int(predictions["predicted_anomaly"].astype(bool).sum())
    return jsonable_encoder({
        "counts": data["counts"],
        "cash": _records(data["cash"]),
        "transactions": _records(data["transactions"]),
        "statuses": _records(data["statuses"]),
        "payment_trend": _records(data["payment_trend"]),
        "anomalies": {
            "scored": int(len(predictions)),
            "flagged": flagged,
            "model_version": metadata.get("model_version", "unavailable"),
        },
    })


@app.post("/api/research/query")
def research_query(request: QuestionRequest) -> dict[str, Any]:
    """Run the existing multi-agent LangGraph workflow for one question."""
    return jsonable_encoder(run_research_question(request.question.strip()))


@app.post("/api/documents/search")
def document_search(request: DocumentSearchRequest) -> dict[str, Any]:
    """Search indexed document pages and optionally generate a grounded answer."""
    question = request.question.strip()
    if request.generate_answer:
        status_info = llm_status()
        if not status_info.get("available"):
            raise HTTPException(
                status_code=503,
                detail="Answer generation is unavailable until the selected LLM provider is configured.",
            )
        from src.rag.rag_pipeline import RAGPipeline

        result = RAGPipeline(get_retriever()).answer(question)
        return jsonable_encoder(result)
    chunks = get_retriever().retrieve(question)
    return jsonable_encoder({
        "answer": None,
        "chunks": chunks,
        "citations": [{"source": chunk.source, "page": chunk.page} for chunk in chunks],
        "generation_status": "not_requested",
    })


@app.post("/api/sql/query")
def sql_query(request: QuestionRequest) -> dict[str, Any]:
    """Run the existing validated, read-only Text-to-SQL pipeline."""
    return jsonable_encoder(run_sql_question(request.question.strip()))


@app.get("/api/anomalies")
def anomalies(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    flagged_only: bool = False,
    vendor_id: str | None = None,
    minimum_amount: float | None = Query(default=None, ge=0),
    maximum_amount: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    """Return a paginated, optionally filtered view of saved model predictions."""
    if minimum_amount is not None and maximum_amount is not None and minimum_amount > maximum_amount:
        raise HTTPException(status_code=422, detail="minimum_amount cannot exceed maximum_amount.")
    predictions, metadata = load_anomaly_outputs()
    if predictions.empty or "predicted_anomaly" not in predictions:
        return {
            "available": False,
            "total": 0,
            "filtered": 0,
            "flagged": 0,
            "items": [],
            "metadata": metadata,
        }

    frame = predictions.copy()
    frame["predicted_anomaly"] = frame["predicted_anomaly"].astype(bool)
    flagged_total = int(frame["predicted_anomaly"].sum())
    filtered = frame
    if flagged_only:
        filtered = filtered.loc[filtered["predicted_anomaly"]]
    if vendor_id:
        filtered = filtered.loc[filtered["vendor_id"].astype(str) == vendor_id]
    if minimum_amount is not None:
        filtered = filtered.loc[pd.to_numeric(filtered["amount"], errors="coerce") >= minimum_amount]
    if maximum_amount is not None:
        filtered = filtered.loc[pd.to_numeric(filtered["amount"], errors="coerce") <= maximum_amount]
    if "anomaly_score" in filtered:
        filtered = filtered.sort_values("anomaly_score", ascending=False)

    total_filtered = len(filtered)
    page = filtered.iloc[offset:offset + limit]
    return jsonable_encoder({
        "available": True,
        "total": len(frame),
        "filtered": total_filtered,
        "flagged": flagged_total,
        "items": _records(page),
        "metadata": metadata,
        "limit": limit,
        "offset": offset,
    })


@app.get("/api/cases")
def cases(status: CaseStatus | None = None) -> dict[str, Any]:
    """List locally persisted investigation cases."""
    return {"cases": list_cases(CASE_DB_PATH, status=status)}


@app.post("/api/cases")
def create_anomaly_case(request: CaseCreateRequest, response: Response) -> dict[str, Any]:
    """Create one idempotent review case from a saved potential anomaly."""
    evidence = _saved_anomaly_evidence(request.transaction_id)
    case, created = create_case(
        request.transaction_id,
        evidence,
        CASE_DB_PATH,
    )
    response.status_code = 201 if created else 200
    return {"case": case, "created": created}


@app.post("/api/ap-payments/import")
def import_ap_payment_snapshot(request: APPaymentImportRequest) -> dict[str, Any]:
    """Persist a validated local AP CSV snapshot without changing the finance database."""
    try:
        result = import_ap_payments(
            request.csv_content,
            request.filename,
            CASE_DB_PATH,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"import": result}


@app.get("/api/ap-payments/imports")
def ap_payment_imports() -> dict[str, Any]:
    """List recent AP CSV snapshots imported into the separate case store."""
    return {"imports": list_ap_payment_imports(CASE_DB_PATH)}


@app.get("/api/ap-payments/duplicates")
def ap_duplicate_candidates(
    batch_id: str | None = Query(default=None, min_length=1, max_length=36),
) -> dict[str, Any]:
    """Return possible exact paid-invoice repeats for the latest or selected snapshot."""
    return list_duplicate_groups(CASE_DB_PATH, batch_id=batch_id)


@app.get("/api/ap-payments/{batch_id}/anomalies")
def ap_anomaly_candidates(batch_id: str) -> dict[str, Any]:
    """Score one uploaded AP snapshot and return exploratory review signals."""
    try:
        return score_ap_payment_batch(batch_id, CASE_DB_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/cases/duplicate-payment")
def create_duplicate_payment_case(
    request: DuplicatePaymentCaseRequest,
    response: Response,
) -> dict[str, Any]:
    """Create an idempotent review case from one imported duplicate-payment candidate."""
    group = get_duplicate_group(request.batch_id, request.duplicate_id, CASE_DB_PATH)
    if group is None:
        raise HTTPException(
            status_code=404,
            detail="Duplicate-payment candidate was not found in that imported snapshot.",
        )
    evidence = {
        "source_type": "duplicate_payment",
        "source_key": group["duplicate_id"],
        "import_batch_id": group["batch_id"],
        "vendor_id": group["vendor_id"],
        "invoice_number": group["invoice_number"],
        "invoice_date": group["invoice_date"],
        "amount": group["amount"],
        "currency": group["currency"],
        "payment_count": group["payment_count"],
        "possible_duplicate_amount": group["possible_duplicate_amount"],
        "payments": group["payments"],
        "rule_checks": group["rule_checks"],
        "vendor_history": group["vendor_history"],
        "same_invoice_records": group["same_invoice_records"],
        "same_invoice_records_truncated": group["same_invoice_records_truncated"],
        "interpretation": group["interpretation"],
    }
    try:
        case, created = create_case_for_source(
            "duplicate_payment",
            group["duplicate_id"],
            evidence,
            CASE_DB_PATH,
            transaction_id=f"duplicate_payment:{group['batch_id']}:{group['duplicate_id']}",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    response.status_code = 201 if created else 200
    return {"case": case, "created": created}


@app.post("/api/cases/ap-anomaly")
def create_ap_anomaly_case(
    request: APAnomalyCaseRequest,
    response: Response,
) -> dict[str, Any]:
    """Create a human-review case for a payment flagged in an uploaded AP snapshot."""
    try:
        screen = score_ap_payment_batch(request.batch_id, CASE_DB_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finding = next(
        (
            item for item in screen.get("findings", [])
            if item.get("payment_id") == request.payment_id
        ),
        None,
    )
    if finding is None:
        raise HTTPException(
            status_code=404,
            detail="No flagged AP anomaly was found for that payment in the selected snapshot.",
        )
    source_key = f"{request.batch_id}:{request.payment_id}"
    evidence = {
        "source_type": "anomaly",
        "source_key": source_key,
        "transaction_id": source_key,
        "payment_id": request.payment_id,
        "import_batch_id": request.batch_id,
        "vendor_id": finding["vendor_id"],
        "invoice_number": finding["invoice_number"],
        "amount": finding["amount"],
        "currency": finding["currency"],
        "payment_status": finding["payment_status"],
        "anomaly_score": finding["anomaly_score"],
        "model_version": screen["model_version"],
        "explanation": finding["explanation"],
        "model_caveat": screen["caveat"],
    }
    try:
        case, created = create_case_for_source(
            "anomaly",
            source_key,
            evidence,
            CASE_DB_PATH,
            transaction_id=source_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    response.status_code = 201 if created else 200
    return {"case": case, "created": created}


@app.get("/api/cases/{case_id}")
def case_detail(case_id: str) -> dict[str, Any]:
    """Return one review case and its append-only event history."""
    case = get_case(case_id, CASE_DB_PATH)
    if case is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    case["documents"] = list_case_documents(case_id, CASE_DB_PATH)
    case["latest_investigation"] = get_latest_case_investigation(case_id, CASE_DB_PATH)
    return case


@app.get("/api/metrics/cases")
def case_workflow_metrics() -> dict[str, Any]:
    """Return reviewer-labeled outcome and case resolution metrics."""
    return get_case_workflow_metrics(CASE_DB_PATH)


@lru_cache(maxsize=1)
def _case_investigator(db_path: str) -> CaseInvestigator:
    return CaseInvestigator(db_path)


@app.post("/api/cases/{case_id}/documents")
async def upload_case_document(
    case_id: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Extract and store selectable PDF text locally for this case only."""
    if get_case(case_id, CASE_DB_PATH) is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    if file.size is not None and file.size > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be at most 5 MB.")
    try:
        content = await file.read(MAX_PDF_BYTES + 1)
    finally:
        await file.close()
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be at most 5 MB.")
    try:
        result = add_case_pdf(case_id, file.filename or "", content, CASE_DB_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    document, created = result
    return {"document": document, "created": created}


@app.delete("/api/cases/{case_id}/documents/{document_id}")
def remove_case_document(case_id: str, document_id: str) -> dict[str, bool]:
    """Remove a local case document and append a removal event to its history."""
    if get_case(case_id, CASE_DB_PATH) is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    if not delete_case_document(case_id, document_id, CASE_DB_PATH):
        raise HTTPException(status_code=404, detail="Case document was not found.")
    return {"deleted": True}


@app.post("/api/cases/{case_id}/investigate")
def investigate_case(
    case_id: str,
    request: CaseInvestigationRequest | None = None,
) -> dict[str, Any]:
    """Run and persist an AP case graph; external generation requires explicit opt-in."""
    case = get_case(case_id, CASE_DB_PATH)
    if case is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    pages = get_case_document_pages(case_id, CASE_DB_PATH)
    options = request or CaseInvestigationRequest()
    report = _case_investigator(str(CASE_DB_PATH)).run(
        case,
        pages,
        question=options.question,
        allow_llm=options.allow_llm,
    )
    saved = record_case_investigation(case_id, report, CASE_DB_PATH)
    if saved is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    return {"investigation": saved}


@app.patch("/api/cases/{case_id}")
def update_anomaly_case(case_id: str, request: CaseUpdateRequest) -> dict[str, Any]:
    """Record a status change, assignment, or comment on a local review case."""
    if not request.model_fields_set:
        raise HTTPException(status_code=422, detail="Provide at least one case update.")
    try:
        case = update_case(
            case_id,
            CASE_DB_PATH,
            status=request.status,
            assigned_to=request.assigned_to,
            update_assignee="assigned_to" in request.model_fields_set,
            actionability=request.actionability,
            update_actionability="actionability" in request.model_fields_set,
            finding_verdict=request.finding_verdict,
            update_finding_verdict="finding_verdict" in request.model_fields_set,
            comment=request.comment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if case is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    updated = get_case(case_id, CASE_DB_PATH)
    if updated is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    return updated


@app.post("/api/cases/{case_id}/comments")
def add_case_comment(case_id: str, request: CaseCommentRequest) -> dict[str, Any]:
    """Append a reviewer comment to a case's event history."""
    case = append_case_comment(case_id, request.comment, CASE_DB_PATH)
    if case is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    updated = get_case(case_id, CASE_DB_PATH)
    if updated is None:
        raise HTTPException(status_code=404, detail="Case was not found.")
    return updated


@app.get("/api/evaluation/latest")
def latest_evaluation() -> dict[str, Any]:
    """Return the latest saved evaluation report without running an evaluation."""
    report, filename = load_latest_evaluation_report(str(EVALUATION_DIR))
    return {"report": report, "filename": filename}


@app.get("/api/knowledge-graph/vendors")
def knowledge_graph_vendors() -> list[dict[str, str]]:
    """List local vendor IDs and labels for the graph selector."""
    connection = connect_readonly(Path(DB_PATH))
    try:
        rows = connection.execute(
            "SELECT vendor_id, vendor_name, category FROM vendors ORDER BY vendor_name"
        ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


@app.get("/api/knowledge-graph/{vendor_id}")
def knowledge_graph(vendor_id: str) -> dict[str, list[dict[str, Any]]]:
    """Build the existing read-only vendor knowledge graph."""
    try:
        graph = build_vendor_knowledge_graph(vendor_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return graph_to_records(graph)
