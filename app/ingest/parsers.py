from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
SUPPORTED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/markdown",
}


@dataclass(frozen=True)
class ParsedElement:
    """Single extracted unit from a document preserving structural metadata."""

    text: str
    page: int
    section: str | None = None
    chunk_type: str = "text"  # "text" | "table"


def _rows_to_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [(cell or "").strip().replace("\n", " ") for cell in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    header = cleaned[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in cleaned[1:]:
        padded: list[str] = [*row, *([""] * max(0, len(header) - len(row)))]
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def parse_pdf(path: Path) -> tuple[list[ParsedElement], int]:
    """Parse PDF pages with PyMuPDF and extract tables intact with pdfplumber."""
    import fitz
    import pdfplumber

    elements: list[ParsedElement] = []
    doc = fitz.open(path)
    page_count = len(doc)

    with pdfplumber.open(path) as plumber_pdf:
        for idx in range(page_count):
            page_num = idx + 1
            text = doc[idx].get_text("text").strip()
            if text:
                elements.append(ParsedElement(text=text, page=page_num, chunk_type="text"))

            if idx < len(plumber_pdf.pages):
                tables = plumber_pdf.pages[idx].extract_tables() or []
                for table_rows in tables:
                    md_table = _rows_to_markdown(table_rows)
                    if md_table:
                        elements.append(
                            ParsedElement(text=md_table, page=page_num, chunk_type="table")
                        )

    doc.close()
    return elements, page_count


def parse_docx(path: Path) -> tuple[list[ParsedElement], int]:
    """Parse DOCX paragraphs while tracking heading sections."""
    import docx

    document = docx.Document(str(path))
    elements: list[ParsedElement] = []
    current_section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            elements.append(
                ParsedElement(
                    text="\n".join(buffer).strip(),
                    page=1,
                    section=current_section,
                    chunk_type="text",
                )
            )
            buffer.clear()

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "") if para.style else ""
        if style_name.lower().startswith("heading"):
            flush()
            current_section = text[:512]
        else:
            buffer.append(text)

    flush()
    return elements, 1


def _is_markdown_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]


def parse_text_or_markdown(path: Path) -> tuple[list[ParsedElement], int]:
    """Parse TXT or Markdown files, preserving headings and keeping tables intact."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    elements: list[ParsedElement] = []
    current_section: str | None = None
    text_buffer: list[str] = []
    table_buffer: list[str] = []
    page_num = 1

    def flush_text() -> None:
        content = "\n".join(text_buffer).strip()
        if content:
            elements.append(
                ParsedElement(
                    text=content,
                    page=page_num,
                    section=current_section,
                    chunk_type="text",
                )
            )
        text_buffer.clear()

    def flush_table() -> None:
        content = "\n".join(table_buffer).strip()
        if content:
            elements.append(
                ParsedElement(
                    text=content,
                    page=page_num,
                    section=current_section,
                    chunk_type="table",
                )
            )
        table_buffer.clear()

    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    page_break_re = re.compile(r"^\s*<!--\s*page:\s*(\d+)\s*-->\s*$", re.IGNORECASE)

    for line in lines:
        pb_match = page_break_re.match(line)
        if pb_match:
            flush_table()
            flush_text()
            page_num = int(pb_match.group(1))
            continue

        if _is_markdown_table_line(line):
            flush_text()
            table_buffer.append(line)
            continue

        if table_buffer:
            flush_table()

        h_match = heading_re.match(line)
        if h_match:
            flush_text()
            current_section = h_match.group(2).strip()[:512]
            continue

        text_buffer.append(line)

    flush_table()
    flush_text()
    return elements, page_num


def parse_document(path: Path) -> tuple[list[ParsedElement], int]:
    """Dispatch document parsing based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix == ".docx":
        return parse_docx(path)
    if suffix in {".txt", ".md"}:
        return parse_text_or_markdown(path)
    raise ValueError(f"Unsupported file extension: {suffix}")
