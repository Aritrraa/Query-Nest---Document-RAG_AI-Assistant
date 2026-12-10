"""Multi-format document extraction with page/sheet metadata and scanned-PDF detection."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docx
import pandas as pd
import pypdf


@dataclass
class ExtractedSegment:
    """A single page, sheet, or logical section extracted from a file."""

    text: str
    page_number: int | None = None
    sheet_name: str | None = None
    section_heading: str | None = None


@dataclass
class ExtractedDocument:
    """Extracted document text segments and enriched metadata."""

    filename: str
    file_type: str
    file_hash: str
    file_size: int
    storage_path: str
    document_title: str | None = None
    author: str | None = None
    publication_date: str | None = None
    page_count: int = 0
    sheet_count: int = 0
    segments: list[ExtractedSegment] = field(default_factory=list)


_DATE_PATTERNS = [
    re.compile(r"(?:Published|Date|Year|Publication Date)\s*[:\-]\s*([A-Za-z0-9,\-\s]{4,30})", re.I),
    re.compile(r"\b(20[0-2]\d|199\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b"),
    re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(?:20[0-2]\d|199\d)\b", re.I),
    re.compile(r"\b(20[0-2]\d|199\d)\b"),
]
_AUTHOR_PATTERN = re.compile(r"^(?:Authors?|By)\s*[:\-]\s*(.+)$", re.I | re.M)
_TITLE_PATTERN = re.compile(r"^(?:Title)\s*[:\-]\s*(.+)$", re.I | re.M)


def compute_file_hash(file_path: Path | str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned: list[str] = []
    blank_run = 0
    for line in lines:
        if not line.strip():
            blank_run += 1
            if blank_run <= 1:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _parse_pdf_date(raw: Any) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    m = re.search(r"D:(\d{4})(\d{2})?(\d{2})?", s)
    if m:
        year = m.group(1)
        month = m.group(2)
        day = m.group(3)
        if month and day:
            return f"{year}-{month}-{day}"
        if month:
            return f"{year}-{month}"
        return year
    m2 = re.search(r"\b(19\d\d|20\d\d)\b", s)
    return m2.group(1) if m2 else None


def _infer_header_metadata(
    first_text: str,
    fallback_title: str,
    existing_title: str | None = None,
    existing_author: str | None = None,
    existing_date: str | None = None,
) -> tuple[str, str | None, str | None]:
    header_slice = first_text[:2000]
    title = existing_title.strip() if existing_title and existing_title.strip() else None
    author = existing_author.strip() if existing_author and existing_author.strip() else None
    pub_date = existing_date.strip() if existing_date and existing_date.strip() else None

    if not title:
        m = _TITLE_PATTERN.search(header_slice)
        if m:
            title = m.group(1).strip()[:200]
        else:
            for line in header_slice.splitlines():
                candidate = line.strip().lstrip("#").strip()
                if 8 <= len(candidate) <= 160 and not candidate.lower().startswith(("abstract", "page ", "author", "published", "date")):
                    title = candidate
                    break
    if not title:
        title = fallback_title

    if not author:
        m = _AUTHOR_PATTERN.search(header_slice)
        if m:
            author = m.group(1).strip()[:200]

    if not pub_date:
        for pat in _DATE_PATTERNS[:3]:
            m = pat.search(header_slice)
            if m:
                pub_date = m.group(0).split(":", 1)[-1].strip() if ":" in m.group(0) else m.group(0).strip()
                pub_date = pub_date[:40]
                break

    if title and title.lower() in {"untitled", "microsoft word", "document"}:
        title = fallback_title

    return title, author, pub_date


def extract_document(file_path: Path | str, original_filename: str | None = None) -> ExtractedDocument:
    """Extract text segments and metadata from PDF, DOCX, XLSX/XLS, or TXT files."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    filename = original_filename or path.name
    ext = path.suffix.lower()
    file_hash = compute_file_hash(path)
    file_size = path.stat().st_size
    fallback_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip()

    segments: list[ExtractedSegment] = []
    raw_title: str | None = None
    raw_author: str | None = None
    raw_date: str | None = None
    page_count = 0
    sheet_count = 0

    if ext == ".pdf":
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            if getattr(reader, "is_encrypted", False):
                try:
                    reader.decrypt("")
                except Exception as exc:
                    raise RuntimeError(f"Encrypted PDF cannot be read without a password: {filename}") from exc

            page_count = len(reader.pages)
            meta = reader.metadata or {}
            raw_title = getattr(meta, "title", None) or meta.get("/Title")
            raw_author = getattr(meta, "author", None) or meta.get("/Author")
            raw_date = _parse_pdf_date(meta.get("/CreationDate") or meta.get("/ModDate"))

            for idx, page in enumerate(reader.pages, start=1):
                page_text = _clean_text(page.extract_text() or "")
                if page_text:
                    first_line = page_text.splitlines()[0].strip()[:120] if page_text else None
                    segments.append(
                        ExtractedSegment(
                            text=page_text,
                            page_number=idx,
                            section_heading=first_line,
                        )
                    )

        if not segments:
            raise ValueError(
                f"'{filename}' appears to be a scanned or image-only PDF with no extractable text layer. "
                "Please upload a text-selectable PDF or convert it via OCR first."
            )

    elif ext == ".docx":
        doc = docx.Document(path)
        props = doc.core_properties
        raw_title = props.title
        raw_author = props.author
        if props.created:
            raw_date = props.created.strftime("%Y-%m-%d")

        current_heading: str | None = None
        buffer: list[str] = []
        section_num = 1

        def flush_docx_section() -> None:
            nonlocal section_num
            text = _clean_text("\n".join(buffer))
            if text:
                segments.append(
                    ExtractedSegment(
                        text=text,
                        page_number=section_num,
                        section_heading=current_heading or f"Section {section_num}",
                    )
                )
                section_num += 1
            buffer.clear()

        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                flush_docx_section()
                current_heading = txt[:160]
                buffer.append(txt)
            else:
                buffer.append(txt)

        # Also extract table contents if present
        for t_idx, table in enumerate(doc.tables, start=1):
            table_rows: list[str] = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    table_rows.append(" | ".join(cells))
            if table_rows:
                buffer.append(f"[Table {t_idx}]\n" + "\n".join(table_rows))

        flush_docx_section()
        page_count = len(segments)
        if not segments:
            raise ValueError(f"No readable text or tables found in DOCX file '{filename}'.")

    elif ext in {".xlsx", ".xls"}:
        with pd.ExcelFile(path) as excel:
            sheet_names = excel.sheet_names
            sheet_count = len(sheet_names)
            for idx, sheet in enumerate(sheet_names, start=1):
                df = excel.parse(sheet_name=sheet)
                df = df.dropna(how="all")
                if df.empty:
                    continue
                lines = [f"Sheet: {sheet}", f"Columns: {', '.join(str(c) for c in df.columns)}"]
                for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
                    pairs = [
                        f"{col}: {val}"
                        for col, val in row.items()
                        if pd.notna(val) and str(val).strip() != ""
                    ]
                    if pairs:
                        lines.append(f"Row {row_idx}: " + " | ".join(pairs))
                text = _clean_text("\n".join(lines))
                if text:
                    segments.append(
                        ExtractedSegment(
                            text=text,
                            page_number=idx,
                            sheet_name=str(sheet),
                            section_heading=f"Sheet: {sheet}",
                        )
                    )
        if not segments:
            raise ValueError(f"No populated rows found across sheets in '{filename}'.")

    elif ext == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned = _clean_text(raw)
        if not cleaned:
            raise ValueError(f"Text file '{filename}' is empty.")

        # Split into logical sections by markdown headings or ~3000 char blocks
        blocks = re.split(r"\n(?=#{1,3}\s+)", cleaned)
        if len(blocks) == 1 and len(cleaned) > 3500:
            paragraphs = cleaned.split("\n\n")
            blocks = []
            cur: list[str] = []
            cur_len = 0
            for p in paragraphs:
                cur.append(p)
                cur_len += len(p)
                if cur_len >= 2500:
                    blocks.append("\n\n".join(cur))
                    cur = []
                    cur_len = 0
            if cur:
                blocks.append("\n\n".join(cur))

        for idx, block in enumerate(blocks, start=1):
            b_clean = _clean_text(block)
            if not b_clean:
                continue
            first_line = b_clean.splitlines()[0].lstrip("#").strip()[:160]
            segments.append(
                ExtractedSegment(
                    text=b_clean,
                    page_number=idx,
                    section_heading=first_line or f"Section {idx}",
                )
            )
        page_count = len(segments)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    first_segment_text = segments[0].text if segments else ""
    title, author, pub_date = _infer_header_metadata(
        first_segment_text,
        fallback_title=fallback_title,
        existing_title=raw_title,
        existing_author=raw_author,
        existing_date=raw_date,
    )

    return ExtractedDocument(
        filename=filename,
        file_type=ext,
        file_hash=file_hash,
        file_size=file_size,
        storage_path=str(path),
        document_title=title,
        author=author,
        publication_date=pub_date,
        page_count=page_count,
        sheet_count=sheet_count,
        segments=segments,
    )
