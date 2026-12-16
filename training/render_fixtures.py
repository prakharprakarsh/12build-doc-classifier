"""Render a sample of test documents to real files (PDF / DOCX / PNG) for the mock document store.

    python -m training.render_fixtures   -> fixtures/docstore/*, fixtures/manifest.jsonl

These files exercise the full Lambda path (fetch -> sniff -> extract -> classify): PDFs with a text
layer, landscape drawing sheets with vector lines and a title block, Word files, and image-only
"scans" with no text layer at all.
"""

from __future__ import annotations

import json
import random
import uuid
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A3, A4, landscape
from reportlab.pdfgen import canvas

from .common import load_corpus, split

OUT = Path("fixtures/docstore")
N_PER_CLASS = 12


def _pdf_text(path: Path, text: str) -> None:
    c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    w, h = A4
    y = h - 50
    for line in text.splitlines() or [""]:
        if y < 50:
            c.showPage()
            y = h - 50
        c.setFont("Helvetica", 9)
        c.drawString(40, y, line[:120])
        y -= 13
    c.save()


def _pdf_drawing(path: Path, text: str, rng: random.Random, with_text: bool = True) -> None:
    size = landscape(A3)
    c = canvas.Canvas(str(path), pagesize=size, invariant=1)
    w, h = size
    c.setLineWidth(1.2)
    for _ in range(rng.randint(12, 30)):  # "walls"
        x, y = rng.uniform(60, w - 360), rng.uniform(60, h - 60)
        if rng.random() < 0.5:
            c.line(x, y, x + rng.uniform(40, 300), y)
        else:
            c.line(x, y, x, y + rng.uniform(40, 250))
    c.rect(w - 300, 30, 270, 170)  # title block
    if with_text:
        lines = text.splitlines()
        tb = [ln for ln in lines if ":" in ln or ln.startswith(("Tekening", "Schaal", "Rev", "Drawing", "Scale"))]
        free = [ln for ln in lines if ln not in tb]
        c.setFont("Helvetica", 7)
        for ln in free:
            c.drawString(rng.uniform(70, w - 420), rng.uniform(80, h - 80), ln[:60])
        for i, ln in enumerate(tb[:14]):
            c.drawString(w - 292, 190 - 11 * (i + 1), ln[:55])
    c.save()


def _pdf_scan(path: Path, rng: random.Random) -> None:
    """Image-only page: shapes but no text layer (what a scanner without OCR produces)."""
    c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    w, h = A4
    for _ in range(40):
        c.setFillGray(rng.uniform(0.2, 0.8))
        c.rect(rng.uniform(40, w - 140), rng.uniform(40, h - 40), rng.uniform(40, 120), 4, fill=1, stroke=0)
    c.save()


def _png_scan(path: Path, rng: random.Random, fmt: str) -> None:
    img = Image.new("L", (425, 550), 245)
    d = ImageDraw.Draw(img)
    for _ in range(60):
        x, y = rng.randint(20, 350), rng.randint(20, 530)
        d.rectangle([x, y, x + rng.randint(15, 70), y + 3], fill=rng.randint(30, 120))
    img.save(path, format=fmt, **({"compression": "tiff_deflate"} if fmt == "TIFF" else {}))


def _docx(path: Path, text: str) -> None:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(str(path))


CASE_EXAMPLE_TEXT = """Bakker Kozijnen B.V.
Ambachtsweg 12
3821 AB Amersfoort

OFFERTE
Offertenummer: OF-2026-214
Datum: 02-11-2026
Betreft: Nieuwbouw 24 woningen Groenhof - fase 2

Geachte heer/mevrouw,

Naar aanleiding van uw aanvraag bieden wij u hierbij vrijblijvend het volgende aan:

- Kunststof kozijnen leveren en monteren (48 st): € 38.400,00
- HR++ beglazing (96 m2): € 9.120,00
- Afkitten en aftimmeren: € 3.250,00

Totaal excl. BTW: € 50.770,00
BTW 21%: € 10.661,70
Totaal incl. BTW: € 61.431,70

Deze offerte is 30 dagen geldig.
Op al onze offertes zijn onze algemene voorwaarden van toepassing.

Met vriendelijke groet,
S. Bakker

Voor akkoord opdrachtgever: ____________"""

CASE_EXAMPLE_REQUEST = {
    "request_id": "b7e4d2a0-1c3f-4e9b-8f62-5a0d9c7e1b34",
    "document_url": "https://docstore.example.com/f/9f1c2e7a.pdf?exp=1761663129&sig=7d1e9c42",
    "metadata": {"document_id": "9f1c2e7a", "tenant_id": "contractor-1042",
                 "file_name": "Offerte_kozijnen_fase2.pdf", "mime_type": "application/pdf"},
}


def _case_example() -> None:
    """The exact request from the case PDF works against the mock store."""
    _pdf_text(OUT / "9f1c2e7a.pdf", CASE_EXAMPLE_TEXT)
    Path("events/case_example_event.json").write_text(json.dumps(CASE_EXAMPLE_REQUEST, indent=2))


def main() -> None:
    rng = random.Random(11)
    _, test_iid, test_unseen, _ = split(load_corpus())
    pool = test_iid + test_unseen
    by_class: dict[str, list[dict]] = {}
    for d in pool:
        by_class.setdefault(d["label"], []).append(d)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()

    manifest = []
    for label, docs in sorted(by_class.items()):
        scanned = [d for d in docs if d["scanned"]][:3]
        picks = scanned + rng.sample([d for d in docs if not d["scanned"]], N_PER_CLASS - len(scanned))
        for d in picks:
            doc_id = d["id"].replace("doc-", "d")
            ext = d["file_name"].rsplit(".", 1)[-1].lower()
            if d["scanned"] and d["detected_type"] in ("png", "jpeg", "tiff"):
                ext = {"png": "png", "jpeg": "jpg", "tiff": "tiff"}[d["detected_type"]]
                _png_scan(OUT / f"{doc_id}.{ext}", rng, {"png": "PNG", "jpg": "JPEG", "tiff": "TIFF"}[ext])
                mime = {"png": "image/png", "jpg": "image/jpeg", "tiff": "image/tiff"}[ext]
            elif d["scanned"]:
                ext, mime = "pdf", "application/pdf"
                (_pdf_drawing(OUT / f"{doc_id}.pdf", "", rng, with_text=False) if label == "drawing"
                 else _pdf_scan(OUT / f"{doc_id}.pdf", rng))
            elif ext == "docx" and label != "drawing":
                _docx(OUT / f"{doc_id}.docx", d["text"])
                mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            else:
                ext, mime = "pdf", "application/pdf"
                (_pdf_drawing(OUT / f"{doc_id}.pdf", d["text"], rng) if label == "drawing"
                 else _pdf_text(OUT / f"{doc_id}.pdf", d["text"]))
            request = {
                "request_id": str(uuid.UUID(int=rng.getrandbits(128))),
                "document_url": f"https://docstore.example.com/f/{doc_id}.{ext}?exp=1761663129&sig={rng.getrandbits(32):08x}",
                "metadata": {"document_id": doc_id, "tenant_id": f"contractor-{rng.randint(1000, 1999)}",
                             "file_name": d["file_name"], "mime_type": mime},
            }
            manifest.append({"label": d["label"], "source_id": d["id"], "template_id": d["template_id"],
                             "filename_kind": d["filename_kind"], "scanned": d["scanned"], "request": request})
    with open("fixtures/manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    _case_example()
    sample = next(m for m in manifest if m["label"] == "quote" and not m["scanned"])
    Path("events").mkdir(exist_ok=True)
    Path("events/sample_event.json").write_text(json.dumps(sample["request"], indent=2))
    api_event = {"version": "2.0", "routeKey": "POST /classify", "requestContext": {"http": {"method": "POST"}},
                 "isBase64Encoded": False, "body": json.dumps(sample["request"])}
    Path("events/api_gateway_event.json").write_text(json.dumps(api_event, indent=2))
    print(f"rendered {len(manifest)} files to {OUT}")


if __name__ == "__main__":
    main()
