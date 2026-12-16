import io

import pytest
from docx import Document
from reportlab.pdfgen import canvas

from doc_classifier.errors import ExtractionError, UnsupportedDocumentError
from doc_classifier.extraction import extract, sniff_type


def make_pdf(lines, pages=1):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for _ in range(pages):
        for i, line in enumerate(lines):
            c.drawString(50, 800 - 15 * i, line)
        c.showPage()
    c.save()
    return buf.getvalue()


def make_docx(lines):
    buf = io.BytesIO()
    d = Document()
    for line in lines:
        d.add_paragraph(line)
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Totaal", "€ 1.000"
    d.save(buf)
    return buf.getvalue()


def test_pdf_text_and_pages():
    doc = extract(make_pdf(["OFFERTE", "Totaal excl. BTW"], pages=3))
    assert doc.detected_type == "pdf"
    assert doc.page_count == 3
    assert "OFFERTE" in doc.text and doc.text_extracted


def test_pdf_page_limit_bounds_work():
    doc = extract(make_pdf(["regel tekst"], pages=5), max_pages=2)
    assert doc.page_count == 5
    assert doc.text.count("regel tekst") == 2


def test_docx_includes_tables():
    doc = extract(make_docx(["AANNEMINGSOVEREENKOMST"]))
    assert doc.detected_type == "docx"
    assert "AANNEMINGSOVEREENKOMST" in doc.text and "Totaal | € 1.000" in doc.text


def test_magic_bytes_beat_wrong_hints():
    assert sniff_type(make_pdf(["x"]), mime_hint="image/png", file_name="foo.docx") == "pdf"


def test_image_has_no_text_but_is_valid():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
    doc = extract(png)
    assert doc.detected_type == "png" and doc.text == "" and not doc.text_extracted


def test_text_file_by_hint():
    assert extract(b"hello world, plain text document", mime_hint="text/plain").detected_type == "text"


def test_unsupported_and_broken_inputs():
    with pytest.raises(UnsupportedDocumentError):
        extract(b"\x00\x01garbage", mime_hint="application/octet-stream")
    with pytest.raises(ExtractionError):
        extract(b"")
    with pytest.raises(ExtractionError):
        extract(b"%PDF-1.4 this is not really a pdf")


def test_text_is_capped():
    doc = extract(b"a" * 50_000, mime_hint="text/plain", max_chars=1000)
    assert len(doc.text) == 1000
