"""Central configuration for Query Nest."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load .env.local first, then .env as fallback
load_dotenv(BASE_DIR / ".env.local")
load_dotenv(BASE_DIR / ".env")


def _load_or_create_secret_key(storage_dir: Path) -> str:
    env_key = os.getenv("FLASK_SECRET_KEY") or os.getenv("SECRET_KEY")
    if env_key:
        return env_key
    key_file = storage_dir / ".flask_secret_key"
    if key_file.exists():
        saved = key_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    storage_dir.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_hex(32)
    key_file.write_text(generated, encoding="utf-8")
    return generated


class Config:
    BASE_DIR = BASE_DIR
    FRONTEND_DIR = BASE_DIR / "frontend"
    TEMPLATE_DIR = FRONTEND_DIR / "templates"
    STATIC_DIR = FRONTEND_DIR / "static"

    STORAGE_DIR = BASE_DIR / "storage"
    UPLOAD_DIR = STORAGE_DIR / "uploads"
    CHROMA_DIR = STORAGE_DIR / "chroma"
    DATABASE_DIR = STORAGE_DIR / "database"
    DB_PATH = DATABASE_DIR / "query_nest.db"
    SAMPLE_CORPUS_DIR = BASE_DIR / "sample_corpus"

    SECRET_KEY = _load_or_create_secret_key(STORAGE_DIR)

    ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xls", ".txt"}
    MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024

    # LLM & Embedding configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip()
    GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    LOCAL_EMBED_MODEL = os.getenv(
        "LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ).strip()
    LOCAL_RERANKER_MODEL = os.getenv(
        "LOCAL_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ).strip()
    USE_RERANKER = os.getenv("USE_RERANKER", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    # Chunking & Retrieval parameters
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "750"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
    TOP_K_VECTOR = int(os.getenv("TOP_K_VECTOR", "12"))
    TOP_K_BM25 = int(os.getenv("TOP_K_BM25", "12"))
    TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "6"))
    CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "query_nest_evidence").strip()

    # API resilience
    LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
    PORT = int(os.getenv("PORT", "5000"))

    @classmethod
    def ensure_directories(cls) -> None:
        for path in (
            cls.STORAGE_DIR,
            cls.UPLOAD_DIR,
            cls.CHROMA_DIR,
            cls.DATABASE_DIR,
            cls.SAMPLE_CORPUS_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)
