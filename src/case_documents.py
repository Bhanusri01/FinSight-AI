"""Local, page-aware PDF attachments for investigation cases."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.case_management import CASE_DB_PATH, get_case

MAX_PDF_BYTES = 5_000_000
MAX_PDF_PAGES = 100
MAX_PAGE_TEXT_CHARS = 50_000
MAX_TOTAL_TEXT_CHARS = 1_000_000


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
        CREATE TABLE IF NOT EXISTS case_documents (
            document_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL REFERENCES investigation_cases(case_id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            extracted_characters INTEGER NOT NULL,
            uploaded_at TEXT NOT NULL,
            UNIQUE(case_id, content_sha256)
        );
        CREATE TABLE IF NOT EXISTS case_document_pages (
            document_id TEXT NOT NULL REFERENCES case_documents(document_id) ON DELETE CASCADE,
            page_number INTEGER NOT NULL,
            text TEXT NOT NULL,
            PRIMARY KEY(document_id, page_number)
        );
        CREATE INDEX IF NOT EXISTS ix_case_documents_case_uploaded
            ON case_documents(case_id, uploaded_at DESC);
        """
    )


def _safe_filename(filename: str) -> str:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name or not name.lower().endswith(".pdf"):
        raise ValueError("Choose a PDF file with a .pdf filename.")
    return name[:255]


def _extract_pages(pdf_bytes: bytes) -> list[str]:
    if not pdf_bytes or len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDF must be between 1 byte and 5 MB.")
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes), strict=True)
    except (PdfReadError, EOFError) as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc
    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ValueError(f"PDF may contain at most {MAX_PDF_PAGES} pages.")

    pages: list[str] = []
    total_characters = 0
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = " ".join((page.extract_text() or "").split())
        except (PdfReadError, ValueError) as exc:
            raise ValueError(f"Could not extract text from PDF page {page_number}.") from exc
        if len(text) > MAX_PAGE_TEXT_CHARS:
            raise ValueError(f"Extracted text on page {page_number} exceeds the supported limit.")
        total_characters += len(text)
        if total_characters > MAX_TOTAL_TEXT_CHARS:
            raise ValueError("Extracted PDF text exceeds the 1 MB supported limit.")
        pages.append(text)
    if not any(pages):
        raise ValueError("No selectable text was found. Scanned PDFs need OCR before upload.")
    return pages


def add_case_pdf(
    case_id: str,
    filename: str,
    pdf_bytes: bytes,
    db_path: str | Path = CASE_DB_PATH,
) -> tuple[dict[str, Any], bool] | None:
    if get_case(case_id, db_path) is None:
        return None
    safe_filename = _safe_filename(filename)
    pages = _extract_pages(pdf_bytes)
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    document_id = str(uuid.uuid4())
    uploaded_at = datetime.now(timezone.utc).isoformat()
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            existing = connection.execute(
                """SELECT document_id, case_id, filename, content_sha256, page_count,
                          extracted_characters, uploaded_at
                   FROM case_documents WHERE case_id = ? AND content_sha256 = ?""",
                (case_id, digest),
            ).fetchone()
            if existing is not None:
                return dict(existing), False
            connection.execute(
                """INSERT INTO case_documents
                   (document_id, case_id, filename, content_sha256, page_count,
                    extracted_characters, uploaded_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    document_id,
                    case_id,
                    safe_filename,
                    digest,
                    len(pages),
                    sum(len(text) for text in pages),
                    uploaded_at,
                ),
            )
            connection.executemany(
                """INSERT INTO case_document_pages(document_id, page_number, text)
                   VALUES (?, ?, ?)""",
                [
                    (document_id, page_number, text)
                    for page_number, text in enumerate(pages, start=1)
                ],
            )
            connection.execute(
                """INSERT INTO case_events(case_id, event_type, actor, details_json, created_at)
                   VALUES (?, 'document_attached', 'Local analyst', ?, ?)""",
                (
                    case_id,
                    json.dumps({
                        "document_id": document_id,
                        "filename": safe_filename,
                        "page_count": len(pages),
                    }, ensure_ascii=True),
                    uploaded_at,
                ),
            )
            connection.execute(
                "UPDATE investigation_cases SET updated_at = ? WHERE case_id = ?",
                (uploaded_at, case_id),
            )
    return {
        "document_id": document_id,
        "case_id": case_id,
        "filename": safe_filename,
        "content_sha256": digest,
        "page_count": len(pages),
        "extracted_characters": sum(len(text) for text in pages),
        "uploaded_at": uploaded_at,
    }, True


def list_case_documents(
    case_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> list[dict[str, Any]]:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        rows = connection.execute(
            """SELECT document_id, case_id, filename, content_sha256, page_count,
                      extracted_characters, uploaded_at
               FROM case_documents WHERE case_id = ?
               ORDER BY uploaded_at DESC, document_id""",
            (case_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_case_document_pages(
    case_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> list[dict[str, Any]]:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        rows = connection.execute(
            """SELECT d.document_id, d.filename, p.page_number, p.text
               FROM case_documents d
               JOIN case_document_pages p ON p.document_id = d.document_id
               WHERE d.case_id = ?
               ORDER BY d.document_id, p.page_number""",
            (case_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_case_document(
    case_id: str,
    document_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> bool:
    with closing(_connect(db_path)) as connection:
        _initialize(connection)
        with connection:
            row = connection.execute(
                """SELECT filename FROM case_documents
                   WHERE case_id = ? AND document_id = ?""",
                (case_id, document_id),
            ).fetchone()
            if row is None:
                return False
            deleted_at = datetime.now(timezone.utc).isoformat()
            connection.execute(
                """INSERT INTO case_events(case_id, event_type, actor, details_json, created_at)
                   VALUES (?, 'document_removed', 'Local analyst', ?, ?)""",
                (
                    case_id,
                    json.dumps({"document_id": document_id, "filename": row["filename"]}),
                    deleted_at,
                ),
            )
            connection.execute(
                "UPDATE investigation_cases SET updated_at = ? WHERE case_id = ?",
                (deleted_at, case_id),
            )
            deleted = connection.execute(
                "DELETE FROM case_documents WHERE case_id = ? AND document_id = ?",
                (case_id, document_id),
            ).rowcount
    return bool(deleted)
