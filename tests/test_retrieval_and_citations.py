"""Tests for hybrid retrieval, metadata filtering, and strict citation validation."""

from __future__ import annotations

from pathlib import Path

from backend.database import DatabaseManager
from backend.evidence.evidence_engine import validate_and_bind_citations
from backend.retrieval import HybridRetriever, RetrievedChunk
from backend.services import EmbeddingService
from backend.services.ingestion_service import IngestionService


def test_hybrid_retrieval_and_document_filtering(isolated_config, tmp_path: Path):
    doc_a = tmp_path / "alpha.txt"
    doc_a.write_text(
        "Title: Alpha Paper\nPublished: 2023\n\n"
        "CRISPR-Cas9 acronym retrieval requires lexical BM25 matching alongside dense embeddings.",
        encoding="utf-8",
    )
    doc_b = tmp_path / "beta.txt"
    doc_b.write_text(
        "Title: Beta Paper\nPublished: 2025\n\n"
        "Cross-encoder reranking with ms-marco-MiniLM-L-6-v2 adds 45ms to 110ms CPU latency.",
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

    rec_a = ingestion.ingest_local_file(doc_a)
    rec_b = ingestion.ingest_local_file(doc_b)

    res = retriever.retrieve("CRISPR-Cas9 lexical BM25", top_k=3)
    assert len(res.chunks) >= 1
    assert res.chunks[0].document_id == rec_a["document_id"]
    assert res.latency_ms >= 0.0

    # Metadata filtering restricts retrieval strictly to doc_b
    filtered = retriever.retrieve(
        "Cross-encoder reranking latency",
        top_k=3,
        document_ids=[rec_b["document_id"]],
    )
    assert len(filtered.chunks) >= 1
    assert all(c.document_id == rec_b["document_id"] for c in filtered.chunks)


def test_citation_validation_strips_fabricated_tags():
    chunks = [
        RetrievedChunk(
            chunk_id="d1_c0000",
            document_id="d1",
            filename="paper1.txt",
            file_type=".txt",
            document_title="Paper One",
            author="Smith",
            publication_date="2024",
            page_number=1,
            sheet_name=None,
            section_heading="Abstract",
            text="Hybrid retrieval improved Recall@5 by 14.2 percent.",
            excerpt="Hybrid retrieval improved Recall@5 by 14.2 percent.",
            citation_id="C1",
        )
    ]
    raw = "Hybrid retrieval boosts Recall@5 [C1], though another fabricated source claims 99% [C99]."
    cleaned, bound, invalid = validate_and_bind_citations(raw, chunks)

    assert "[C1]" in cleaned
    assert "[C99]" not in cleaned
    assert invalid == ["C99"]
    assert len(bound) == 1
    assert bound[0]["chunk_id"] == "d1_c0000"
    assert bound[0]["filename"] == "paper1.txt"
