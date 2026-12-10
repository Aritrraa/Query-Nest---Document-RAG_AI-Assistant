"""Comprehensive tests for Knowledge Graph extraction, normalization, validation, clusters, and cross-doc links."""

from __future__ import annotations

from pathlib import Path

from app import create_app
from backend.database import DatabaseManager
from backend.graph.knowledge_graph import (
    KnowledgeGraphBuilder,
    normalize_entity_name,
    normalize_relation_type,
)
from backend.retrieval import HybridRetriever
from backend.services import EmbeddingService, LLMService
from backend.services.ingestion_service import IngestionService
from config import Config


def test_entity_and_relation_normalization():
    k1, lbl1, t1 = normalize_entity_name("sentence-transformers/all-MiniLM-L6-v2", "Concept")
    k2, lbl2, t2 = normalize_entity_name("all-MiniLM-L6-v2", "Algorithm")
    assert k1 == k2
    assert lbl1 == lbl2 == "all-MiniLM-L6-v2"
    assert t1 == t2 == "Algorithm"

    k3, lbl3, _ = normalize_entity_name("Reciprocal Rank Fusion", "Concept")
    k4, lbl4, _ = normalize_entity_name("BM25Okapi", "Concept")
    assert lbl3 == "Hybrid RRF"
    assert lbl4 == "BM25"
    assert k3 != k4

    assert normalize_relation_type("compares") == "COMPARES_WITH"
    assert normalize_relation_type("outperforms") == "IMPROVES"
    assert normalize_relation_type("unknown_rel") == "ASSOCIATED_WITH"


def test_duplicate_merging_validation_clusters_and_cross_doc(isolated_config, tmp_path: Path):
    doc1 = tmp_path / "study_one.txt"
    doc1.write_text(
        "Title: Study One\nAuthors: Alice Smith\nPublished: 2023\n\n"
        "Hybrid RRF combines BM25 and all-MiniLM-L6-v2 on MS MARCO. "
        "Hybrid RRF improves Recall@5 over dense retrieval.",
        encoding="utf-8",
    )
    doc2 = tmp_path / "study_two.txt"
    doc2.write_text(
        "Title: Study Two\nAuthors: Bob Lee\nPublished: 2025\n\n"
        "Reciprocal Rank Fusion uses ChromaDB and sentence-transformers/all-MiniLM-L6-v2 on MS MARCO. "
        "Cross-encoder reranking contradicts naive small-chunk assumptions on SciFact.",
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
    rec1 = ingestion.ingest_local_file(doc1)
    rec2 = ingestion.ingest_local_file(doc2)

    class StubKGLLM:
        is_configured = True
        model_name = "stub"

        def generate_json(self, prompt: str, **_kw):
            # Map C1/C2 dynamically by inspecting prompt chunk labels
            c_study1 = "C1" if "[C1] study_one.txt" in prompt else "C2"
            c_study2 = "C2" if c_study1 == "C1" else "C1"
            return {
                "entities": [
                    {"name": "Hybrid RRF", "type": "Method", "description": "Fusion method.", "citation_ids": [c_study1]},
                    {"name": "Reciprocal Rank Fusion", "type": "Concept", "description": "Duplicate alias.", "citation_ids": [c_study2]},
                    {"name": "all-MiniLM-L6-v2", "type": "Algorithm", "citation_ids": [c_study1]},
                    {"name": "sentence-transformers/all-MiniLM-L6-v2", "type": "Algorithm", "citation_ids": [c_study2]},
                    {"name": "MS MARCO", "type": "Dataset", "citation_ids": [c_study1, c_study2]},
                    {"name": "ChromaDB", "type": "Technology", "citation_ids": [c_study2]},
                    {"name": "Cross-Encoder Reranking", "type": "Method", "citation_ids": [c_study2]},
                    {"name": "SciFact", "type": "Dataset", "citation_ids": [c_study2]},
                    {"name": "HallucinatedEntityXYZ", "type": "Concept", "citation_ids": [c_study1]},
                ],
                "relationships": [
                    {
                        "source": "Hybrid RRF",
                        "target": "all-MiniLM-L6-v2",
                        "relation": "USES",
                        "citation_id": c_study1,
                        "evidence_note": "Hybrid RRF combines BM25 and all-MiniLM-L6-v2.",
                        "inferred": False,
                        "confidence": 0.92,
                    },
                    {
                        "source": "Reciprocal Rank Fusion",
                        "target": "ChromaDB",
                        "relation": "USES",
                        "citation_id": c_study2,
                        "evidence_note": "Reciprocal Rank Fusion uses ChromaDB.",
                        "inferred": False,
                        "confidence": 0.9,
                    },
                    {
                        "source": "Cross-Encoder Reranking",
                        "target": "SciFact",
                        "relation": "EVALUATES",
                        "citation_id": c_study2,
                        "evidence_note": "Tested on SciFact.",
                        "inferred": True,
                        "confidence": 0.65,
                    },
                    {
                        # Ungrounded relationship: ChromaDB is NOT in study_one.txt!
                        "source": "Hybrid RRF",
                        "target": "ChromaDB",
                        "relation": "USES",
                        "citation_id": c_study1,
                        "evidence_note": "Should be rejected because ChromaDB is not in study_one.",
                        "inferred": False,
                    },
                    {
                        # Invalid citation ID
                        "source": "Hybrid RRF",
                        "target": "SciFact",
                        "relation": "EVALUATES",
                        "citation_id": "C99",
                        "evidence_note": "Invalid citation.",
                        "inferred": False,
                    },
                ],
            }

    kg = KnowledgeGraphBuilder(db=db, llm=StubKGLLM())  # type: ignore[arg-type]
    res = kg.build_graph()

    labels = {n["label"] for n in res["nodes"]}
    # Duplicate aliases merged into canonical nodes
    assert "Hybrid RRF" in labels
    assert "Reciprocal Rank Fusion" not in labels
    assert "all-MiniLM-L6-v2" in labels
    assert "sentence-transformers/all-MiniLM-L6-v2" not in labels
    # Hallucinated entity not in chunk text is rejected
    assert "HallucinatedEntityXYZ" not in labels

    # Cross-document entities discovered across doc1 and doc2
    cross_names = {c["canonical_name"] for c in res["cross_document_entities"]}
    assert {"Hybrid RRF", "all-MiniLM-L6-v2", "MS MARCO"}.issubset(cross_names)

    # Clusters generated via NetworkX
    assert res["stats"]["cluster_count"] >= 1
    assert len(res["clusters"]) == res["stats"]["cluster_count"]
    assert res["clusters"][0]["entity_count"] >= 2

    # Validate direct vs inferred edge counts and rejection of ungrounded C1/C99 edges
    assert res["stats"]["edge_count"] == 3
    assert res["stats"]["direct_edges_count"] == 2
    assert res["stats"]["inferred_edges_count"] == 1
    for e in res["edges"]:
        assert e["citation"]["chunk_id"]
        assert e["source_document"] in {"study_one.txt", "study_two.txt"}
        assert e["extraction_method"] == "llm_extraction"

    # Filtered by single document_id returns only that document's entities
    filtered = kg.build_graph(document_ids=[rec1["document_id"]])
    assert all(
        rec1["document_id"] in n["source_document_ids"] and rec2["document_id"] not in n["source_document_ids"]
        for n in filtered["nodes"]
    )

    # Deleting doc2 invalidates cached graph and updates refreshed graph
    ingestion.delete_document(rec2["document_id"])
    refreshed = kg.build_graph()
    assert refreshed["cached"] is False
    refreshed_labels = {n["label"] for n in refreshed["nodes"]}
    assert "ChromaDB" not in refreshed_labels
    assert refreshed["cross_document_entities"] == []


def test_knowledge_graph_api_on_sample_corpus(isolated_config):
    app = create_app(isolated_config)
    app.extensions["query_nest"]["ingestion"].load_sample_corpus(Config.SAMPLE_CORPUS_DIR)
    client = app.test_client()

    res = client.post("/api/knowledge-graph", json={})
    assert res.status_code == 200
    data = res.get_json()
    assert data["extraction_mode"] == "nlp_fallback+networkx"
    assert data["stats"]["node_count"] >= 8
    assert data["stats"]["edge_count"] >= 2
    assert data["stats"]["cluster_count"] >= 1
    assert data["stats"]["cross_document_count"] >= 2
    assert len(data["cross_document_entities"]) == data["stats"]["cross_document_count"]
