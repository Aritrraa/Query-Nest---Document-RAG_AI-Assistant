"""SQLite persistence layer for documents, chunks, conversations, verifications, and analyses."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Thread-safe SQLite repository manager for Query Nest."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    file_size INTEGER NOT NULL,
                    storage_path TEXT NOT NULL,
                    document_title TEXT,
                    author TEXT,
                    publication_date TEXT,
                    page_count INTEGER DEFAULT 0,
                    sheet_count INTEGER DEFAULT 0,
                    chunk_count INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'processing',
                    error_message TEXT,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    document_title TEXT,
                    author TEXT,
                    publication_date TEXT,
                    page_number INTEGER,
                    sheet_name TEXT,
                    section_heading TEXT,
                    text TEXT NOT NULL,
                    token_estimate INTEGER DEFAULT 0,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    mode TEXT,
                    content TEXT NOT NULL,
                    citations_json TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS claim_verifications (
                    verification_id TEXT PRIMARY KEY,
                    claim TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    analysis_type TEXT NOT NULL,
                    corpus_signature TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_analyses_type_sig ON analyses(analysis_type, corpus_signature);

                CREATE TABLE IF NOT EXISTS workspace_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def upsert_document(self, doc: dict[str, Any]) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, file_type, file_hash, file_size, storage_path,
                    document_title, author, publication_date, page_count, sheet_count,
                    chunk_count, status, error_message, is_sample, created_at
                ) VALUES (
                    :document_id, :filename, :file_type, :file_hash, :file_size, :storage_path,
                    :document_title, :author, :publication_date, :page_count, :sheet_count,
                    :chunk_count, :status, :error_message, :is_sample, :created_at
                )
                ON CONFLICT(document_id) DO UPDATE SET
                    filename=excluded.filename,
                    file_type=excluded.file_type,
                    file_hash=excluded.file_hash,
                    file_size=excluded.file_size,
                    storage_path=excluded.storage_path,
                    document_title=excluded.document_title,
                    author=excluded.author,
                    publication_date=excluded.publication_date,
                    page_count=excluded.page_count,
                    sheet_count=excluded.sheet_count,
                    chunk_count=excluded.chunk_count,
                    status=excluded.status,
                    error_message=excluded.error_message,
                    is_sample=excluded.is_sample
                """,
                {
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_hash": doc["file_hash"],
                    "file_size": doc["file_size"],
                    "storage_path": doc["storage_path"],
                    "document_title": doc.get("document_title"),
                    "author": doc.get("author"),
                    "publication_date": doc.get("publication_date"),
                    "page_count": doc.get("page_count", 0),
                    "sheet_count": doc.get("sheet_count", 0),
                    "chunk_count": doc.get("chunk_count", 0),
                    "status": doc.get("status", "processing"),
                    "error_message": doc.get("error_message"),
                    "is_sample": 1 if doc.get("is_sample") else 0,
                    "created_at": doc.get("created_at") or utc_now_iso(),
                },
            )

    def insert_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, document_id, chunk_index, filename, file_type,
                    document_title, author, publication_date, page_number,
                    sheet_name, section_heading, text, token_estimate
                ) VALUES (
                    :chunk_id, :document_id, :chunk_index, :filename, :file_type,
                    :document_title, :author, :publication_date, :page_number,
                    :sheet_name, :section_heading, :text, :token_estimate
                )
                """,
                chunks,
            )

    def get_chunks(self, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE document_id IN ({placeholders}) ORDER BY document_id, chunk_index",
                    document_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks ORDER BY document_id, chunk_index"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        with self.connection() as conn:
            placeholders = ",".join("?" for _ in chunk_ids)
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
            return {row["chunk_id"]: dict(row) for row in rows}

    def delete_document(self, document_id: str) -> dict[str, Any] | None:
        doc = self.get_document(document_id)
        if not doc:
            return None
        with self.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM analyses")
        return doc

    def clear_all_documents(self) -> list[dict[str, Any]]:
        docs = self.list_documents()
        with self.connection() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM analyses")
            conn.execute("DELETE FROM claim_verifications")
        return docs

    def get_corpus_signature(self) -> str:
        docs = self.list_documents(status="indexed")
        if not docs:
            return "empty"
        key = "|".join(
            sorted(f"{d['document_id']}:{d['chunk_count']}" for d in docs)
        )
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------
    def create_conversation(self, title: str = "New Research Session") -> dict[str, Any]:
        now = utc_now_iso()
        conv = {
            "conversation_id": str(uuid.uuid4()),
            "title": title,
            "created_at": now,
            "updated_at": now,
        }
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, title, created_at, updated_at)
                VALUES (:conversation_id, :title, :created_at, :updated_at)
                """,
                conv,
            )
        return conv

    def get_or_create_conversation(
        self, conversation_id: str | None = None, title: str = "Research Session"
    ) -> dict[str, Any]:
        if conversation_id:
            with self.connection() as conn:
                row = conn.execute(
                    "SELECT * FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
                if row:
                    return dict(row)
        return self.create_conversation(title=title)

    def list_conversations(self, include_empty: bool = False) -> list[dict[str, Any]]:
        having_clause = "" if include_empty else "HAVING COUNT(m.message_id) > 0"
        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, COUNT(m.message_id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.conversation_id
                GROUP BY c.conversation_id
                {having_clause}
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        mode: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        msg = {
            "message_id": str(uuid.uuid4()),
            "conversation_id": conversation_id,
            "role": role,
            "mode": mode,
            "content": content,
            "citations_json": json.dumps(citations or []),
            "metadata_json": json.dumps(metadata or {}),
            "created_at": now,
        }
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    message_id, conversation_id, role, mode, content,
                    citations_json, metadata_json, created_at
                ) VALUES (
                    :message_id, :conversation_id, :role, :mode, :content,
                    :citations_json, :metadata_json, :created_at
                )
                """,
                msg,
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, conversation_id),
            )
        return msg

    def get_messages(
        self, conversation_id: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["citations"] = json.loads(item.pop("citations_json") or "[]")
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
                results.append(item)
            return results

    def clear_conversation(self, conversation_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)
            )
            conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )

    # ------------------------------------------------------------------
    # Claim Verifications & Cached Analyses
    # ------------------------------------------------------------------
    def save_claim_verification(
        self, claim: str, verdict: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        record = {
            "verification_id": str(uuid.uuid4()),
            "claim": claim,
            "verdict": verdict,
            "result_json": json.dumps(result),
            "created_at": utc_now_iso(),
        }
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO claim_verifications (
                    verification_id, claim, verdict, result_json, created_at
                ) VALUES (
                    :verification_id, :claim, :verdict, :result_json, :created_at
                )
                """,
                record,
            )
        return {
            "verification_id": record["verification_id"],
            "claim": claim,
            "verdict": verdict,
            "created_at": record["created_at"],
            **result,
        }

    def list_claim_verifications(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM claim_verifications ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                data = json.loads(r["result_json"])
                out.append(
                    {
                        "verification_id": r["verification_id"],
                        "claim": r["claim"],
                        "verdict": r["verdict"],
                        "created_at": r["created_at"],
                        **data,
                    }
                )
            return out

    def get_cached_analysis(
        self, analysis_type: str, corpus_signature: str
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM analyses
                WHERE analysis_type = ? AND corpus_signature = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (analysis_type, corpus_signature),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["result_json"])

    def save_analysis(
        self, analysis_type: str, corpus_signature: str, result: dict[str, Any]
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM analyses WHERE analysis_type = ?",
                (analysis_type,),
            )
            conn.execute(
                """
                INSERT INTO analyses (
                    analysis_id, analysis_type, corpus_signature, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    analysis_type,
                    corpus_signature,
                    json.dumps(result),
                    utc_now_iso(),
                ),
            )

    def purge_analyses(self) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM analyses")

    def get_settings(self) -> dict[str, str]:
        with self.connection() as conn:
            rows = conn.execute("SELECT key, value FROM workspace_settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def update_settings(self, updates: dict[str, str]) -> dict[str, str]:
        now = utc_now_iso()
        with self.connection() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO workspace_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (str(k), str(v), now),
                )
        return self.get_settings()
