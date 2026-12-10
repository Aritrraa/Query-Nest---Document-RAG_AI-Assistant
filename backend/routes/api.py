"""REST API and frontend routes for Query Nest."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request

from backend.analysis import ClaimVerifier, ContradictionLab, ResearchIntelligenceService
from backend.database import DatabaseManager
from backend.evidence import EvidenceEngine
from backend.graph import KnowledgeGraphBuilder
from backend.retrieval import HybridRetriever
from backend.services import (
    LLMRateLimitError,
    LLMService,
    LLMServiceError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.services.ingestion_service import DuplicateDocumentError, IngestionService

logger = logging.getLogger(__name__)


def _handle_llm_error(exc: Exception) -> tuple[Any, int]:
    if isinstance(exc, LLMUnavailableError):
        return jsonify({"error": str(exc), "error_type": "llm_unavailable"}), 503
    if isinstance(exc, LLMRateLimitError):
        return jsonify({"error": str(exc), "error_type": "rate_limit"}), 429
    if isinstance(exc, LLMTimeoutError):
        return jsonify({"error": str(exc), "error_type": "timeout"}), 504
    if isinstance(exc, LLMServiceError):
        return jsonify({"error": str(exc), "error_type": "llm_error"}), 502
    return jsonify({"error": str(exc)}), 500


def create_blueprints(
    db: DatabaseManager,
    retriever: HybridRetriever,
    ingestion: IngestionService,
    evidence_engine: EvidenceEngine,
    claim_verifier: ClaimVerifier,
    contradiction_lab: ContradictionLab,
    knowledge_graph: KnowledgeGraphBuilder,
    intelligence: ResearchIntelligenceService,
    llm: LLMService,
    sample_corpus_dir: Path,
    evaluation_dir: Path,
) -> tuple[Blueprint, Blueprint]:
    web_bp = Blueprint("web", __name__)
    api_bp = Blueprint("api", __name__, url_prefix="/api")

    @web_bp.route("/")
    def landing():
        return render_template("landing.html")

    @web_bp.route("/workspace")
    def workspace():
        return render_template("index.html")

    @api_bp.route("/health", methods=["GET"])
    def health():
        docs = db.list_documents(status="indexed")
        return jsonify(
            {
                "status": "ok",
                "indexed_documents": len(docs),
                "total_chunks": sum(d.get("chunk_count", 0) for d in docs),
                "vector_count": retriever.count_vectors(),
                "llm_configured": llm.is_configured,
                "llm_model": llm.model_name,
                "last_used_model": llm.last_used_model,
                "embedding_provider": retriever.embedder.provider,
                "corpus_signature": db.get_corpus_signature(),
            }
        )

    # ------------------------------------------------------------------
    # Document Library & Ingestion
    # ------------------------------------------------------------------
    @api_bp.route("/documents", methods=["GET"])
    def list_documents():
        return jsonify({"documents": db.list_documents()})

    @api_bp.route("/documents/upload", methods=["POST"])
    def upload_documents():
        files = request.files.getlist("file")
        if not files or all(not (f.filename or "").strip() for f in files):
            return jsonify({"error": "No files provided."}), 400

        uploaded: list[dict[str, Any]] = []
        duplicates: list[str] = []
        errors: list[str] = []

        for file_storage in files:
            if not (file_storage.filename or "").strip():
                continue
            try:
                doc = ingestion.ingest_uploaded_file(file_storage)
                uploaded.append(doc)
            except DuplicateDocumentError as exc:
                duplicates.append(str(exc))
            except Exception as exc:
                errors.append(f"{file_storage.filename}: {exc}")

        status_code = 200 if (uploaded or duplicates) and not errors else (207 if (uploaded or duplicates) else 400)
        return (
            jsonify(
                {
                    "uploaded": uploaded,
                    "duplicates": duplicates,
                    "errors": errors,
                    "documents": db.list_documents(),
                }
            ),
            status_code,
        )

    @api_bp.route("/documents/<document_id>", methods=["DELETE"])
    def delete_document(document_id: str):
        deleted = ingestion.delete_document(document_id)
        if not deleted:
            return jsonify({"error": "Document not found."}), 404
        return jsonify(
            {
                "message": "Document and associated chunks/vectors deleted.",
                "documents": db.list_documents(),
            }
        )

    @api_bp.route("/documents/clear", methods=["POST"])
    def clear_documents():
        count = ingestion.clear_all()
        return jsonify(
            {
                "message": f"Cleared {count} document(s), vector entries, and cached analyses.",
                "documents": [],
            }
        )

    @api_bp.route("/sample-corpus/load", methods=["POST"])
    def load_sample_corpus():
        try:
            result = ingestion.load_sample_corpus(sample_corpus_dir)
            return jsonify({**result, "documents": db.list_documents()})
        except Exception as exc:
            logger.exception("Failed loading sample corpus")
            return jsonify({"error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Conversations & Research Chat
    # ------------------------------------------------------------------
    @api_bp.route("/conversations", methods=["GET"])
    def list_conversations():
        return jsonify({"conversations": db.list_conversations()})

    @api_bp.route("/conversations", methods=["POST"])
    def create_conversation():
        payload = request.get_json(silent=True) or {}
        title = str(payload.get("title") or "New Research Session").strip()[:80]
        conv = db.create_conversation(title=title or "New Research Session")
        return jsonify({"conversation": conv})

    @api_bp.route("/conversations/<conversation_id>/messages", methods=["GET"])
    def get_messages(conversation_id: str):
        return jsonify({"messages": db.get_messages(conversation_id)})

    @api_bp.route("/conversations/<conversation_id>", methods=["DELETE"])
    def clear_conversation(conversation_id: str):
        db.clear_conversation(conversation_id)
        return jsonify({"message": "Conversation cleared."})

    @api_bp.route("/chat", methods=["POST"])
    def research_chat():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Question is required."}), 400

        conversation_id = payload.get("conversation_id")
        mode = str(payload.get("mode") or "direct").strip().lower()
        doc_ids = payload.get("document_ids") or None
        if isinstance(doc_ids, list):
            doc_ids = [str(d) for d in doc_ids if d]

        try:
            result = evidence_engine.answer_question(
                question=question,
                conversation_id=conversation_id,
                mode=mode,
                document_ids=doc_ids,
            )
            return jsonify(result)
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Research chat failed")
            return jsonify({"error": str(exc)}), 500

    @api_bp.route("/summarize", methods=["POST"])
    def summarize_documents():
        payload = request.get_json(silent=True) or {}
        doc_ids = payload.get("document_ids") or None
        if isinstance(doc_ids, list):
            doc_ids = [str(d) for d in doc_ids if d]
        try:
            result = evidence_engine.summarize_documents(document_ids=doc_ids)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Document summarization failed")
            return jsonify({"error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Claim Verification Engine
    # ------------------------------------------------------------------
    @api_bp.route("/verify-claim", methods=["POST"])
    def verify_claim():
        payload = request.get_json(silent=True) or {}
        claim = str(payload.get("claim") or "").strip()
        if not claim:
            return jsonify({"error": "Claim statement is required."}), 400
        doc_ids = payload.get("document_ids") or None
        if isinstance(doc_ids, list):
            doc_ids = [str(d) for d in doc_ids if d]

        try:
            result = claim_verifier.verify_claim(claim=claim, document_ids=doc_ids)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Claim verification failed")
            return jsonify({"error": str(exc)}), 500

    @api_bp.route("/verifications", methods=["GET"])
    def list_verifications():
        return jsonify({"verifications": db.list_claim_verifications()})

    # ------------------------------------------------------------------
    # Contradiction Lab
    # ------------------------------------------------------------------
    @api_bp.route("/contradictions", methods=["POST"])
    def detect_contradictions():
        payload = request.get_json(silent=True) or {}
        doc_ids = payload.get("document_ids") or None
        if isinstance(doc_ids, list):
            doc_ids = [str(d) for d in doc_ids if d]
        topic_focus = str(payload.get("topic_focus") or "").strip()
        force_refresh = bool(payload.get("force_refresh", False))

        try:
            result = contradiction_lab.analyze(
                document_ids=doc_ids,
                topic_focus=topic_focus,
                force_refresh=force_refresh,
            )
            return jsonify(result)
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Contradiction lab failed")
            return jsonify({"error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Knowledge Graph Explorer
    # ------------------------------------------------------------------
    @api_bp.route("/knowledge-graph", methods=["POST"])
    def get_knowledge_graph():
        payload = request.get_json(silent=True) or {}
        doc_ids = payload.get("document_ids") or None
        if isinstance(doc_ids, list):
            doc_ids = [str(d) for d in doc_ids if d]
        force_refresh = bool(payload.get("force_refresh", False))

        try:
            result = knowledge_graph.build_graph(
                document_ids=doc_ids, force_refresh=force_refresh
            )
            return jsonify(result)
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Knowledge graph build failed")
            return jsonify({"error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Research Intelligence (Gaps, Methodology Comparison, Timeline)
    # ------------------------------------------------------------------
    @api_bp.route("/intelligence/gaps", methods=["POST"])
    def research_gaps():
        payload = request.get_json(silent=True) or {}
        doc_ids = payload.get("document_ids") or None
        force_refresh = bool(payload.get("force_refresh", False))
        try:
            return jsonify(
                intelligence.analyze_gaps(
                    document_ids=doc_ids, force_refresh=force_refresh
                )
            )
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Research gaps failed")
            return jsonify({"error": str(exc)}), 500

    @api_bp.route("/intelligence/methodologies", methods=["POST"])
    def methodology_comparison():
        payload = request.get_json(silent=True) or {}
        doc_ids = payload.get("document_ids") or None
        force_refresh = bool(payload.get("force_refresh", False))
        try:
            return jsonify(
                intelligence.compare_methodologies(
                    document_ids=doc_ids, force_refresh=force_refresh
                )
            )
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Methodology comparison failed")
            return jsonify({"error": str(exc)}), 500

    @api_bp.route("/intelligence/timeline", methods=["POST"])
    def research_timeline():
        payload = request.get_json(silent=True) or {}
        doc_ids = payload.get("document_ids") or None
        force_refresh = bool(payload.get("force_refresh", False))
        try:
            return jsonify(
                intelligence.build_timeline(
                    document_ids=doc_ids, force_refresh=force_refresh
                )
            )
        except LLMServiceError as exc:
            return _handle_llm_error(exc)
        except Exception as exc:
            logger.exception("Research timeline failed")
            return jsonify({"error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Evaluation Benchmark Results (read-only from actual runs)
    # ------------------------------------------------------------------
    @api_bp.route("/evaluation", methods=["GET"])
    def evaluation_results():
        res_file = evaluation_dir / "evaluation_results.json"
        if not res_file.exists():
            return jsonify({"available": False, "results": None})
        try:
            data = json.loads(res_file.read_text(encoding="utf-8"))
            return jsonify({"available": True, "results": data})
        except Exception as exc:
            return jsonify({"available": False, "error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Safe Workspace Settings (never expose plaintext API keys)
    # ------------------------------------------------------------------
    def _build_settings_payload() -> dict[str, Any]:
        saved = db.get_settings()
        key = llm.api_key or ""
        masked = f"••••••{key[-4:]}" if len(key) >= 6 else ("Configured" if key else "Not configured")
        available = list(LLMService.SUPPORTED_MODELS)
        if llm.model_name and llm.model_name not in available:
            available.insert(0, llm.model_name)
        return {
            "llm_configured": llm.is_configured,
            "api_key_masked": masked,
            "llm_model": llm.model_name,
            "last_used_model": llm.last_used_model,
            "available_models": available,
            "embedding_provider": retriever.embedder.provider,
            "local_embed_model": retriever.embedder.local_model,
            "use_reranker": retriever.use_reranker,
            "reranker_model": retriever.reranker_model_name,
            "default_chat_mode": saved.get("default_chat_mode", "direct"),
            "researcher_name": saved.get("researcher_name", "Lead Researcher"),
            "researcher_org": saved.get("researcher_org", "Query Nest Research Lab"),
            "max_upload_mb": current_app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
        }

    @api_bp.route("/settings", methods=["GET"])
    def get_settings():
        return jsonify(_build_settings_payload())

    @api_bp.route("/settings", methods=["POST"])
    def update_settings():
        payload = request.get_json(silent=True) or {}
        updates: dict[str, str] = {}

        if "llm_model" in payload:
            model = str(payload["llm_model"]).strip()
            allowed = set(LLMService.SUPPORTED_MODELS)
            if llm.model_name:
                allowed.add(llm.model_name)
            if model not in allowed:
                return jsonify({"error": f"Unsupported model '{model}'."}), 400
            llm.model_name = model
            llm.last_used_model = model
            updates["llm_model"] = model

        if "use_reranker" in payload:
            flag = bool(payload["use_reranker"])
            retriever.use_reranker = flag
            updates["use_reranker"] = "true" if flag else "false"

        if "default_chat_mode" in payload:
            mode = str(payload["default_chat_mode"]).strip()
            if mode not in {"direct", "deep_research", "critical_review"}:
                return jsonify({"error": "Invalid default_chat_mode."}), 400
            updates["default_chat_mode"] = mode

        if "researcher_name" in payload:
            name = str(payload["researcher_name"]).strip()[:80]
            if name:
                updates["researcher_name"] = name

        if "researcher_org" in payload:
            org = str(payload["researcher_org"]).strip()[:100]
            if org:
                updates["researcher_org"] = org

        if updates:
            db.update_settings(updates)
        return jsonify(_build_settings_payload())

    @api_bp.app_errorhandler(413)
    def file_too_large(_err):
        return (
            jsonify(
                {
                    "error": f"Uploaded payload exceeds the maximum limit of {current_app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB."
                }
            ),
            413,
        )

    return web_bp, api_bp
