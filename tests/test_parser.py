from io import BytesIO

from docx import Document
from pypdf import PdfWriter
import pytest

from src.parser import parse_resume


def test_docx_text():
    doc = Document()
    doc.add_paragraph("Python SQL analyst")
    stream = BytesIO()
    doc.save(stream)
    assert "Python SQL analyst" in parse_resume("resume.docx", stream.getvalue())


def test_blank_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    stream = BytesIO()
    writer.write(stream)
    assert not parse_resume("resume.pdf", stream.getvalue()).strip()


def test_unsupported_format():
    with pytest.raises(ValueError):
        parse_resume("resume.xlsx", b"example")
