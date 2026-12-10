"""Orchestrates file validation, duplicate detection, extraction, chunking, SQLite, and ChromaDB indexing."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from backend.database import DatabaseManager
from backend.ingestion import chunk_extracted_document, compute_file_hash, extract_document
from backend.retrieval import HybridRetriever

logger = logging.getLogger(__name__)


class DuplicateDocumentError(ValueError):
    """Raised when an identical document (matching SHA-256) is already indexed."""

    def __init__(self, message: str, existing_doc: dict[str, Any]) -> None:
        super().__init__(message)
        self.existing_doc = existing_doc


class IngestionService:
    """Handles upload lifecycle, duplicate prevention, indexing, and cleanup."""

    def __init__(
        self,
        db: DatabaseManager,
        retriever: HybridRetriever,
        upload_dir: Path | str,
        allowed_extensions: set[str],
        chunk_size: int = 750,
        chunk_overlap: int = 120,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_extensions = {e.lower() for e in allowed_extensions}
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_uploaded_file(self, file_storage: FileStorage) -> dict[str, Any]:
        raw_name = file_storage.filename or ""
        filename = secure_filename(raw_name)
        if not filename:
            raise ValueError("Invalid or empty filename.")

        ext = Path(filename).suffix.lower()
        if ext not in self.allowed_extensions:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(self.allowed_extensions))}"
            )

        document_id = uuid.uuid4().hex[:12]
        dest_path = self.upload_dir / f"{document_id}_{filename}"
        file_storage.save(dest_path)

        if dest_path.stat().st_size == 0:
            dest_path.unlink(missing_ok=True)
            raise ValueError(f"Uploaded file '{filename}' is empty (0 bytes).")

        try:
            return self._process_and_index(
                file_path=dest_path,
                document_id=document_id,
                original_filename=filename,
                is_sample=False,
                cleanup_on_duplicate=True,
            )
        except Exception:
            if dest_path.exists() and not self.db.get_document(document_id):
                dest_path.unlink(missing_ok=True)
            raise

    def ingest_local_file(
        self, source_path: Path | str, is_sample: bool = False
    ) -> dict[str, Any]:
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {src}")
        ext = src.suffix.lower()
        if ext not in self.allowed_extensions:
            raise ValueError(f"Unsupported file type '{ext}'.")

        file_hash = compute_file_hash(src)
        existing = self.db.get_document_by_hash(file_hash)
        if existing and existing.get("status") == "indexed":
            raise DuplicateDocumentError(
                f"'{src.name}' is already indexed as '{existing['filename']}'.",
                existing,
            )

        document_id = uuid.uuid4().hex[:12]
        dest_path = self.upload_dir / f"{document_id}_{secure_filename(src.name)}"
        shutil.copy2(src, dest_path)

        try:
            return self._process_and_index(
                file_path=dest_path,
                document_id=document_id,
                original_filename=src.name,
                is_sample=is_sample,
                cleanup_on_duplicate=True,
            )
        except Exception:
            if dest_path.exists() and not self.db.get_document(document_id):
                dest_path.unlink(missing_ok=True)
            raise

    def _process_and_index(
        self,
        file_path: Path,
        document_id: str,
        original_filename: str,
        is_sample: bool,
        cleanup_on_duplicate: bool,
    ) -> dict[str, Any]:
        file_hash = compute_file_hash(file_path)
        existing = self.db.get_document_by_hash(file_hash)
        if existing and existing.get("status") == "indexed":
            if cleanup_on_duplicate and file_path.exists():
                file_path.unlink(missing_ok=True)
            raise DuplicateDocumentError(
                f"Duplicate document skipped: '{original_filename}' matches already-indexed '{existing['filename']}'.",
                existing,
            )

        ext = file_path.suffix.lower()
        file_size = file_path.stat().st_size

        # Remove failed previous attempt with same hash if present
        if existing and existing.get("status") != "indexed":
            self.delete_document(existing["document_id"])

        self.db.upsert_document(
            {
                "document_id": document_id,
                "filename": original_filename,
                "file_type": ext,
                "file_hash": file_hash,
                "file_size": file_size,
                "storage_path": str(file_path),
                "status": "processing",
                "is_sample": is_sample,
            }
        )

        try:
            extracted = extract_document(file_path, original_filename=original_filename)
            chunks = chunk_extracted_document(
                document_id=document_id,
                extracted=extracted,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            if not chunks:
                raise ValueError(f"No usable text chunks could be created from '{original_filename}'.")

            self.db.insert_chunks(chunks)
            self.retriever.index_chunks(chunks)
            self.db.purge_analyses()

            doc_record = {
                "document_id": document_id,
                "filename": original_filename,
                "file_type": ext,
                "file_hash": file_hash,
                "file_size": file_size,
                "storage_path": str(file_path),
                "document_title": extracted.document_title,
                "author": extracted.author,
                "publication_date": extracted.publication_date,
                "page_count": extracted.page_count,
                "sheet_count": extracted.sheet_count,
                "chunk_count": len(chunks),
                "status": "indexed",
                "error_message": None,
                "is_sample": is_sample,
            }
            self.db.upsert_document(doc_record)
            return self.db.get_document(document_id) or doc_record
        except Exception as exc:
            logger.exception("Ingestion failed for %s", original_filename)
            self.db.upsert_document(
                {
                    "document_id": document_id,
                    "filename": original_filename,
                    "file_type": ext,
                    "file_hash": file_hash,
                    "file_size": file_size,
                    "storage_path": str(file_path),
                    "status": "failed",
                    "error_message": str(exc),
                    "is_sample": is_sample,
                }
            )
            raise

    def delete_document(self, document_id: str) -> bool:
        doc = self.db.delete_document(document_id)
        if not doc:
            return False
        self.retriever.delete_document(document_id)
        storage_path = Path(doc["storage_path"])
        if storage_path.exists() and self.upload_dir in storage_path.parents:
            storage_path.unlink(missing_ok=True)
        return True

    def clear_all(self) -> int:
        docs = self.db.clear_all_documents()
        self.retriever.clear_all()
        for doc in docs:
            p = Path(doc["storage_path"])
            if p.exists() and self.upload_dir in p.parents:
                p.unlink(missing_ok=True)
        return len(docs)

    def load_sample_corpus(self, sample_dir: Path) -> dict[str, Any]:
        if not sample_dir.exists():
            raise FileNotFoundError(f"Sample corpus directory not found: {sample_dir}")

        loaded: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[str] = []

        files = sorted(
            [
                p
                for p in sample_dir.iterdir()
                if p.is_file() and p.suffix.lower() in self.allowed_extensions
            ]
        )
        for path in files:
            try:
                doc = self.ingest_local_file(path, is_sample=True)
                loaded.append(doc)
            except DuplicateDocumentError:
                skipped.append(path.name)
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")

        return {
            "loaded": loaded,
            "skipped_duplicates": skipped,
            "errors": errors,
        }
