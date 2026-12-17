"""Run all deterministic FinSight evaluation suites and write JSON/Markdown reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import sklearn

from src.evaluation.agent_evaluation import evaluate_agents
from src.evaluation.ml_evaluation import evaluate_saved_model
from src.evaluation.rag_evaluation import evaluate_rag
from src.evaluation.safety_evaluation import evaluate_safety
from src.evaluation.sql_evaluation import evaluate_sql

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "experiments" / "evaluation"


def _artifact_snapshot() -> dict[str, str]:
    """Hash immutable project inputs to detect accidental writes during evaluation."""
    paths = [ROOT / "data" / "finsight.db",
             *(ROOT / "data" / "raw" / name for name in
               ("vendors.csv", "transactions.csv", "payments.csv", "cash_balances.csv")),
             ROOT / "data" / "models" / "isolation_forest_pipeline.joblib"]
    return {path.relative_to(ROOT).as_posix(): _sha256(path) for path in paths if path.is_file()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _vector_snapshot(store: Any) -> dict[str, Any]:
    """Fingerprint the indexed IDs, source metadata, text and vector contents."""
    import numpy as np

    collection = store.collection
    payload = collection.get(include=["documents", "metadatas", "embeddings"])
    rows = sorted(zip(payload["ids"], payload["documents"], payload["metadatas"],
                      payload["embeddings"]), key=lambda row: row[0])
    digest = hashlib.sha256()
    for identifier, document, metadata, embedding in rows:
        record = json.dumps({"id": identifier, "document": document, "metadata": metadata},
                            sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        vector = np.asarray(embedding, dtype="<f4").tobytes()
        digest.update(len(record).to_bytes(8, "big"))
        digest.update(record)
        digest.update(len(vector).to_bytes(8, "big"))
        digest.update(vector)
    return {"chunk_count": len(rows), "sha256": digest.hexdigest()}


def _run_suite(function: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return {"status": "completed", "results": function()}
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def run_all(*, output_dir: Path = REPORT_DIR, k: int = 5) -> dict[str, Any]:
    """Execute all suites, persist a report pair, and return the machine result."""
    from src.rag.retriever import Retriever
    from src.rag.vector_store import DEFAULT_MODEL, VectorStore

    started = datetime.now(timezone.utc)
    before = _artifact_snapshot()
    suites: dict[str, dict[str, Any]] = {}
    store: VectorStore | None = None
    try:
        store = VectorStore()
        before["data/vector_store/financial_documents"] = _vector_snapshot(store)["sha256"]
        retriever = Retriever(store, top_k=k)
        suites["rag"] = _run_suite(lambda: evaluate_rag(retriever, k=k))
    except Exception as exc:
        suites["rag"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    suites["sql"] = _run_suite(evaluate_sql)
    suites["ml"] = _run_suite(evaluate_saved_model)
    suites["agents"] = _run_suite(evaluate_agents)
    suites["safety"] = _run_suite(evaluate_safety)
    after = _artifact_snapshot()
    if store is not None:
        after["data/vector_store/financial_documents"] = _vector_snapshot(store)["sha256"]
    artifact_integrity = {"passed": before == after, "before": before, "after": after,
                          "checked_files": sorted(before)}
    completed = datetime.now(timezone.utc)
    model_version = None
    ml_suite = suites.get("ml", {}).get("results", {})
    if ml_suite:
        model_version = ml_suite.get("model_version")
    result = {
        "timestamp_utc": started.isoformat(),
        "completed_utc": completed.isoformat(),
        "duration_seconds": round((completed - started).total_seconds(), 3),
        "configuration": {"python_version": platform.python_version(),
                          "scikit_learn_version": sklearn.__version__,
                          "embedding_model": DEFAULT_MODEL, "retrieval_k": k,
                          "generation_mode": "deterministic or mocked; no live LLM calls",
                          "ml_model_version": model_version},
        "suites": suites,
        "artifact_integrity": artifact_integrity,
        "overall_status": "completed" if all(s.get("status") == "completed" for s in suites.values())
        and artifact_integrity["passed"] else "issues_detected",
        "secrets_included": False,
    }
    result["report_files"] = write_reports(result, output_dir, stamp=started.strftime("%Y%m%dT%H%M%S%fZ"))
    return result


def write_reports(result: dict[str, Any], output_dir: Path, *, stamp: str | None = None) -> dict[str, str]:
    """Write unique machine and human reports without exposing secrets."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    json_path = output_dir / f"evaluation_{stamp}.json"
    markdown_path = output_dir / f"evaluation_{stamp}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    markdown_path.write_text(render_markdown(result), encoding="utf-8")
    return {"json": json_path.relative_to(ROOT).as_posix() if json_path.is_relative_to(ROOT) else str(json_path),
            "markdown": markdown_path.relative_to(ROOT).as_posix()
            if markdown_path.is_relative_to(ROOT) else str(markdown_path)}


def render_markdown(result: dict[str, Any]) -> str:
    """Render a concise human-readable summary from the exact machine metrics."""
    lines = ["# FinSight AI Evaluation Report", "",
             f"- Started (UTC): {result['timestamp_utc']}",
             f"- Duration: {result['duration_seconds']} seconds",
             f"- Overall status: **{result['overall_status']}**",
             f"- Model version: {result['configuration'].get('ml_model_version') or 'unavailable'}",
             f"- Live LLM calls: no", "", "## Suite results", "",
             "| Suite | Status | Key metrics |", "|---|---|---|"]
    for name, suite in result["suites"].items():
        metrics = suite.get("results", {})
        if name == "rag":
            summary = ", ".join(f"{key}={metrics.get(key)}" for key in
                                 ("mean_precision_at_k", "mean_recall_at_k", "mean_reciprocal_rank",
                                  "source_document_accuracy", "page_citation_correctness_rate"))
        elif name == "sql":
            summary = ", ".join(f"{key}={metrics.get(key)}" for key in
                                 ("generation_validity_rate", "sql_execution_success_rate", "execution_accuracy"))
        elif name == "ml":
            baseline = metrics.get("saved_model_baseline", {})
            summary = ", ".join(f"{key}={baseline.get(key)}" for key in
                                 ("precision", "recall", "f1", "roc_auc", "average_precision"))
            holdout = metrics.get("chronological_holdout_diagnostic", {})
            summary += "; holdout precision/recall/F1=" + "/".join(
                str(holdout.get(key)) for key in ("precision", "recall", "f1"))
        elif name == "agents":
            summary = ", ".join(f"{key}={metrics.get(key)}" for key in
                                 ("routing_accuracy", "graph_completion_rate", "verification_rate"))
        else:
            summary = ", ".join(f"{key}={metrics.get(key)}" for key in
                                 ("fabricated_citation_rejected", "unsupported_numerical_claim_rejected",
                                  "missing_evidence_abstention"))
        if suite.get("error"):
            summary = suite["error"]
        lines.append(f"| {name} | {suite['status']} | {summary} |")
    lines += ["", "## Safety checks", ""]
    safety = result["suites"].get("safety", {}).get("results", {})
    sql_safety = safety.get("sql_injection_and_read_only", {})
    lines.append(f"- Unsafe SQL rejection before execution: {sql_safety.get('passed_count', 0)}/{sql_safety.get('case_count', 0)} cases.")
    for label, key in (("Prompt injection treated as untrusted", "prompt_injection_treated_as_untrusted"),
                       ("Fabricated citation rejected", "fabricated_citation_rejected"),
                       ("Unsupported number rejected", "unsupported_numerical_claim_rejected"),
                       ("Causal language flagged", "unsupported_causal_language_flagged"),
                       ("No-context abstention", "missing_evidence_abstention"),
                       ("Synthetic sensitive marker absent from logs", "synthetic_sensitive_marker_absent_from_logs")):
        lines.append(f"- {label}: {safety.get(key, 'not evaluated')}.")
    ml = result["suites"].get("ml", {}).get("results", {})
    baseline = ml.get("saved_model_baseline", {})
    imbalance = ml.get("class_imbalance", {})
    if baseline:
        lines += ["", "## Anomaly diagnostics", "",
                  f"- Saved-model in-sample confusion matrix [TN, FP; FN, TP]: {baseline.get('confusion_matrix_labels_0_1')}.",
                  f"- Labeled anomaly prevalence: {imbalance.get('anomaly_prevalence')} ({imbalance.get('anomaly_count')} of {imbalance.get('normal_count', 0) + imbalance.get('anomaly_count', 0)} rows).",
                  f"- Saved model false positives: {ml.get('false_positive_analysis', {}).get('false_positive_count')}.",
                  "- Threshold diagnostics (training/evaluation set, not deployable estimates):"]
        for item in ml.get("threshold_diagnostics", []):
            lines.append(f"  - score quantile {item['score_quantile']}: precision={item['precision']}, recall={item['recall']}, F1={item['f1']}.")
        holdout = ml.get("chronological_holdout_diagnostic", {})
        if holdout:
            lines += ["- Separate chronological holdout diagnostic (first year train, later year test):",
                      f"  - Precision={holdout.get('precision')}; recall={holdout.get('recall')}; F1={holdout.get('f1')}; ROC-AUC={holdout.get('roc_auc')}; average precision={holdout.get('average_precision')}.",
                      f"  - Confusion matrix [TN, FP; FN, TP]: {holdout.get('confusion_matrix_labels_0_1')}.",
                      f"  - Split: {holdout.get('train_rows')} train rows / {holdout.get('test_rows')} test rows, cutoff {holdout.get('split_cutoff')}.",
                      "  - This is a diagnostic refit using existing code; it did not overwrite the saved model.",]
    lines += ["", "## Limitations", "",
              "- The SQL suite uses mocked, authored SQL cases; its rates measure validator/executor behavior, not LLM SQL-generation quality.",
              "- RAG evaluation measures retrieval against a small physical-page relevance set; it does not evaluate generated answers or semantic entailment.",
              "- The saved anomaly model is scored against synthetic labels in-sample; this is descriptive and not an unbiased deployment estimate.",
              "- Synthetic anomaly labels are not evidence of real-world fraud, and passing checks do not establish production safety.",
              f"- Immutable database, CSV, and model file hashes unchanged: {result['artifact_integrity']['passed']}.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FinSight deterministic AI evaluations.")
    parser.add_argument("--k", type=int, default=5, help="RAG retrieval cutoff used for ranking metrics.")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    result = run_all(output_dir=args.output_dir, k=args.k)
    print(f"Evaluation status: {result['overall_status']}")
    print(f"JSON report: {result['report_files']['json']}")
    print(f"Markdown report: {result['report_files']['markdown']}")
    for name, suite in result["suites"].items():
        print(f"{suite['status'].upper()}: {name}" + (f" — {suite['error']}" if suite.get("error") else ""))
    return 0 if result["overall_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
