"""Metadata-preserving sentence-aware document chunker."""

from __future__ import annotations

from typing import Any

from llama_index.core.node_parser import SentenceSplitter

from .extractor import ExtractedDocument


def chunk_extracted_document(
    document_id: str,
    extracted: ExtractedDocument,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[dict[str, Any]]:
    """Split each extracted segment into overlapping chunks while preserving provenance metadata."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for segment in extracted.segments:
        raw_pieces = splitter.split_text(segment.text)
        if not raw_pieces and segment.text.strip():
            raw_pieces = [segment.text.strip()]

        for piece in raw_pieces:
            text = piece.strip()
            if len(text) < 20 and len(raw_pieces) > 1:
                continue
            chunk_id = f"{document_id}_c{chunk_counter:04d}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "chunk_index": chunk_counter,
                    "filename": extracted.filename,
                    "file_type": extracted.file_type,
                    "document_title": extracted.document_title,
                    "author": extracted.author,
                    "publication_date": extracted.publication_date,
                    "page_number": segment.page_number,
                    "sheet_name": segment.sheet_name,
                    "section_heading": segment.section_heading,
                    "text": text,
                    "token_estimate": max(1, len(text.split())),
                }
            )
            chunk_counter += 1

    return chunks
