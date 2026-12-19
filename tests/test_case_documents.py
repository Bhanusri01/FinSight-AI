import io

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.case_documents import (
    add_case_pdf,
    delete_case_document,
    get_case_document_pages,
    list_case_documents,
)
from src.case_management import create_case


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
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


def test_case_pdf_is_extracted_page_aware_idempotent_and_removable(tmp_path):
    database = tmp_path / "cases.db"
    case, _ = create_case("T-PDF", {"transaction_id": "T-PDF"}, database)
    pdf = _text_pdf("Invoice INV-041 duplicate payment policy")

    added, created = add_case_pdf(case["case_id"], "invoice.pdf", pdf, database)
    repeated, repeated_created = add_case_pdf(
        case["case_id"], "invoice.pdf", pdf, database
    )
    pages = get_case_document_pages(case["case_id"], database)

    assert created
    assert not repeated_created
    assert repeated["document_id"] == added["document_id"]
    assert pages[0]["page_number"] == 1
    assert "INV-041" in pages[0]["text"]
    assert len(list_case_documents(case["case_id"], database)) == 1
    assert delete_case_document(case["case_id"], added["document_id"], database)
    assert get_case_document_pages(case["case_id"], database) == []


@pytest.mark.parametrize(("filename", "content", "error"), [
    ("invoice.txt", b"not a pdf", "Choose a PDF file"),
    ("invoice.pdf", b"not a pdf", "not a readable PDF"),
    ("blank.pdf", None, "No selectable text"),
])
def test_case_pdf_rejects_unsupported_or_unreadable_documents(
    tmp_path, filename, content, error
):
    database = tmp_path / "cases.db"
    case, _ = create_case("T-PDF-2", {"transaction_id": "T-PDF-2"}, database)
    pdf = content if content is not None else PdfWriter()
    if content is None:
        pdf.add_blank_page(width=250, height=200)
        output = io.BytesIO()
        pdf.write(output)
        pdf = output.getvalue()

    with pytest.raises(ValueError, match=error):
        add_case_pdf(case["case_id"], filename, pdf, database)
