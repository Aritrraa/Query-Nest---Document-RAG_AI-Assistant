"""Tests for multi-format extraction, metadata preservation, duplicate detection, and deletion."""

from __future__ import annotations

from pathlib import Path
import docx
import pandas as pd
import pypdf
import pytest

from backend.database import DatabaseManager
from backend.ingestion import chunk_extracted_document, extract_document
from backend.retrieval import HybridRetriever
from backend.services import EmbeddingService
from backend.services.ingestion_service import DuplicateDocumentError, IngestionService


def test_docx_and_multisheet_xlsx_extraction_and_metadata(tmp_path: Path):
    # Create multi-section DOCX
    docx_path = tmp_path / "study.docx"
    d = docx.Document()
    d.core_properties.title = "Docx Evidence Study"
    d.core_properties.author = "A. Researcher"
    d.add_heading("Introduction", level=1)
    d.add_paragraph("Hybrid retrieval blends dense vector search with lexical BM25 scoring.")
    d.add_heading("Limitations", level=1)
    d.add_paragraph("Evaluation covered only English corpora.")
    d.save(docx_path)

    extracted_docx = extract_document(docx_path)
    assert extracted_docx.document_title == "Docx Evidence Study"
    assert extracted_docx.author == "A. Researcher"
    assert len(extracted_docx.segments) >= 2

    chunks_docx = chunk_extracted_document("doc_1", extracted_docx)
    assert len(chunks_docx) >= 2
    assert all(c["document_id"] == "doc_1" and c["filename"] == "study.docx" for c in chunks_docx)

    # Create multi-sheet XLSX
    xlsx_path = tmp_path / "metrics.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame([{"Method": "BM25", "Recall5": 0.67}]).to_excel(
            writer, sheet_name="Summary", index=False
        )
        pd.DataFrame([{"Issue": "Scanned PDFs", "Impact": "High"}]).to_excel(
            writer, sheet_name="Risks", index=False
        )

    extracted_xlsx = extract_document(xlsx_path)
    assert extracted_xlsx.sheet_count == 2
    sheet_names = {seg.sheet_name for seg in extracted_xlsx.segments}
    assert sheet_names == {"Summary", "Risks"}

    chunks_xlsx = chunk_extracted_document("doc_2", extracted_xlsx)
    assert {c["sheet_name"] for c in chunks_xlsx} == {"Summary", "Risks"}


def test_duplicate_detection_persistence_and_deletion(isolated_config, tmp_path: Path):
    sample_txt = tmp_path / "paper.txt"
    sample_txt.write_text(
        "Title: Retrieval Benchmarks\nAuthors: Jane Doe\nPublished: 2024\n\n"
        "Hybrid RRF retrieval outperforms pure BM25 on semantic queries by 18 percent.",
        encoding="utf-8",
    )

    db = DatabaseManager(isolated_config.DB_PATH)
    embedder = EmbeddingService(provider="local", local_model=isolated_config.LOCAL_EMBED_MODEL)
    retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        chroma_dir=isolated_config.CHROMA_DIR,
        collection_name=isolated_config.CHROMA_COLLECTION,
        use_reranker=False,
    )
    ingestion = IngestionService(
        db=db,
        retriever=retriever,
        upload_dir=isolated_config.UPLOAD_DIR,
        allowed_extensions=isolated_config.ALLOWED_EXTENSIONS,
    )

    doc = ingestion.ingest_local_file(sample_txt)
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] >= 1
    assert retriever.count_vectors() == doc["chunk_count"]

    # Duplicate upload must be rejected
    with pytest.raises(DuplicateDocumentError):
        ingestion.ingest_local_file(sample_txt)

    # Verify deletion removes DB record, chunks, vector entries, and uploaded file
    assert ingestion.delete_document(doc["document_id"]) is True
    assert db.get_document(doc["document_id"]) is None
    assert db.get_chunks([doc["document_id"]]) == []
    assert retriever.count_vectors() == 0
    assert not Path(doc["storage_path"]).exists()


def test_scanned_pdf_without_text_layer_raises_clear_error(tmp_path: Path):
    blank_pdf = tmp_path / "scanned_empty.pdf"
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(blank_pdf, "wb") as f:
        writer.write(f)

    with pytest.raises(ValueError, match="scanned or image-only PDF"):
        extract_document(blank_pdf)
