"""Query Nest — AI-Powered Evidence Intelligence & Research Platform."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask

from backend.analysis import ClaimVerifier, ContradictionLab, ResearchIntelligenceService
from backend.database import DatabaseManager
from backend.evidence import EvidenceEngine
from backend.graph import KnowledgeGraphBuilder
from backend.retrieval import HybridRetriever
from backend.routes import create_blueprints
from backend.services import EmbeddingService, LLMService
from backend.services.ingestion_service import IngestionService
from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(config_cls: type[Config] = Config) -> Flask:
    """Application factory creating a fully wired Query Nest Flask instance."""
    config_cls.ensure_directories()

    app = Flask(
        __name__,
        template_folder=str(config_cls.TEMPLATE_DIR),
        static_folder=str(config_cls.STATIC_DIR),
    )
    app.secret_key = config_cls.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config_cls.MAX_CONTENT_LENGTH

    db = DatabaseManager(config_cls.DB_PATH)
    saved_settings = db.get_settings()
    active_model = saved_settings.get("llm_model") or config_cls.GEMINI_CHAT_MODEL
    active_reranker = (
        saved_settings["use_reranker"].lower() == "true"
        if "use_reranker" in saved_settings
        else config_cls.USE_RERANKER
    )
    embedder = EmbeddingService(
        provider=config_cls.EMBEDDING_PROVIDER,
        local_model=config_cls.LOCAL_EMBED_MODEL,
        gemini_api_key=config_cls.GEMINI_API_KEY,
        gemini_model=config_cls.GEMINI_EMBED_MODEL,
    )
    llm = LLMService(
        api_key=config_cls.GEMINI_API_KEY,
        model_name=active_model,
        timeout_seconds=config_cls.LLM_TIMEOUT_SECONDS,
    )
    retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        chroma_dir=config_cls.CHROMA_DIR,
        collection_name=config_cls.CHROMA_COLLECTION,
        use_reranker=active_reranker,
        reranker_model_name=config_cls.LOCAL_RERANKER_MODEL,
    )
    ingestion = IngestionService(
        db=db,
        retriever=retriever,
        upload_dir=config_cls.UPLOAD_DIR,
        allowed_extensions=config_cls.ALLOWED_EXTENSIONS,
        chunk_size=config_cls.CHUNK_SIZE,
        chunk_overlap=config_cls.CHUNK_OVERLAP,
    )
    evidence_engine = EvidenceEngine(db=db, retriever=retriever, llm=llm)
    claim_verifier = ClaimVerifier(db=db, retriever=retriever, llm=llm)
    contradiction_lab = ContradictionLab(db=db, llm=llm)
    knowledge_graph = KnowledgeGraphBuilder(db=db, llm=llm)
    intelligence = ResearchIntelligenceService(db=db, llm=llm)

    evaluation_dir = Path(config_cls.BASE_DIR) / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    with app.app_context():
        web_bp, api_bp = create_blueprints(
            db=db,
            retriever=retriever,
            ingestion=ingestion,
            evidence_engine=evidence_engine,
            claim_verifier=claim_verifier,
            contradiction_lab=contradiction_lab,
            knowledge_graph=knowledge_graph,
            intelligence=intelligence,
            llm=llm,
            sample_corpus_dir=config_cls.SAMPLE_CORPUS_DIR,
            evaluation_dir=evaluation_dir,
        )
        app.register_blueprint(web_bp)
        app.register_blueprint(api_bp)

    app.extensions["query_nest"] = {
        "db": db,
        "retriever": retriever,
        "ingestion": ingestion,
        "evidence_engine": evidence_engine,
        "claim_verifier": claim_verifier,
        "contradiction_lab": contradiction_lab,
        "knowledge_graph": knowledge_graph,
        "intelligence": intelligence,
        "llm": llm,
    }
    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=Config.PORT, debug=False)
