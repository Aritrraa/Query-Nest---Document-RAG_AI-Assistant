"""Shared test fixtures for Query Nest."""

from __future__ import annotations

from pathlib import Path
import pytest

from config import Config


@pytest.fixture()
def isolated_config(tmp_path: Path):
    class TestConfig(Config):
        STORAGE_DIR = tmp_path / "storage"
        UPLOAD_DIR = STORAGE_DIR / "uploads"
        CHROMA_DIR = STORAGE_DIR / "chroma"
        DATABASE_DIR = STORAGE_DIR / "database"
        DB_PATH = DATABASE_DIR / "test_query_nest.db"
        SAMPLE_CORPUS_DIR = Config.SAMPLE_CORPUS_DIR
        GEMINI_API_KEY = ""
        USE_RERANKER = False
        EMBEDDING_PROVIDER = "local"
        CHROMA_COLLECTION = "test_query_nest_evidence"

    TestConfig.ensure_directories()
    return TestConfig
