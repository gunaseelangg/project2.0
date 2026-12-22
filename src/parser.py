from io import BytesIO

from docx import Document
from pypdf import PdfReader


def parse_resume(filename, content):
    extension = filename.rsplit(".", 1)[-1].lower()
    if extension == "pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages)
    if extension == "docx":
        doc = Document(BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs]
        paragraphs.extend(cell.text for table in doc.tables for row in table.rows for cell in row.cells)
        return "\n".join(paragraphs)
    if extension == "txt":
        return content.decode("utf-8-sig", errors="replace")
    raise ValueError("Please upload PDF, DOCX or TXT.")
