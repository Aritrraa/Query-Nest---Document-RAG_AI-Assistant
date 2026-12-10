"""End-to-end Flask API, claim verification, contradiction, knowledge graph, and intelligence tests."""

from __future__ import annotations

from typing import Any

from app import create_app


class FakeLLMService:
    """Deterministic stub simulating structured Gemini JSON outputs for offline unit tests."""

    is_configured = True
    model_name = "gemini-2.5-flash (test-stub)"

    def generate_text(self, prompt: str, **_kwargs: Any) -> str:
        if "Rewrite the latest question" in prompt:
            return "Hybrid RRF retrieval and Cross-Encoder reranking latency trade-offs"
        return "Summary output"

    def generate_json(self, prompt: str, **_kwargs: Any) -> Any:
        if "answer_markdown" in prompt:
            return {
                "answer_markdown": "Hybrid RRF improves Recall@5 over dense search [C1] while Cross-Encoder reranking adds CPU latency [C2].",
                "supported_by_documents": ["Hybrid RRF increases Recall@5 [C1]."],
                "reasonable_interpretations": ["Teams must balance latency against synthesis precision."],
                "gaps_or_unestablished": ["GPU latency scaling is not established."],
                "cited_ids": ["C1", "C2"],
            }
        if "summary_markdown" in prompt:
            return {
                "summary_markdown": "### Objectives\nEvaluating RAG retrieval pipelines [C1].",
                "cited_ids": ["C1"],
            }
        if "supporting_evidence" in prompt:
            return {
                "verdict": "CONTRADICTED",
                "confidence": "HIGH",
                "confidence_explanation": "Multiple sources explicitly quantify non-zero reranker latency.",
                "explanation": "Documents explicitly report 45 to 110 ms added CPU latency [C1].",
                "context_comparison": "Measured across CPU inference nodes.",
                "supporting_evidence": [],
                "contradicting_evidence": [
                    {"citation_id": "C1", "point": "Cross-encoder reranking adds 45-110 ms latency."}
                ],
            }
        if "potential_contradictions" in prompt:
            return {
                "summary": "Chunk granularity recommendations diverge depending on whether a reranker is present.",
                "potential_contradictions": [
                    {
                        "topic": "Optimal Chunk Size",
                        "conflict_type": "Contextual / Methodological Difference",
                        "is_genuine_conflict": False,
                        "citation_a": "C1",
                        "statement_a": "256-token chunks maximize Recall@5 precision.",
                        "citation_b": "C6",
                        "statement_b": "1000-token chunks outperform 256-token chunks when paired with Cross-Encoder reranking.",
                        "explanation": "Different retrieval architectures explain the apparent conflict.",
                    }
                ],
            }
        if "relationships" in prompt:
            return {
                "entities": [
                    {"name": "Hybrid RRF", "type": "Method", "citation_ids": ["C1"]},
                    {"name": "ChromaDB", "type": "Technology", "citation_ids": ["C1"]},
                ],
                "relationships": [
                    {
                        "source": "Hybrid RRF",
                        "target": "ChromaDB",
                        "relation": "USES",
                        "citation_id": "C1",
                        "evidence_note": "Dense vectors stored in ChromaDB.",
                        "inferred": False,
                    }
                ],
            }
        if "repeated_limitations" in prompt:
            return {
                "repeated_limitations": [
                    {"limitation": "CPU latency scaling", "observation": "Noted across studies.", "citation_ids": ["C1"]}
                ],
                "high_attention_topics": [
                    {"topic": "Hybrid retrieval", "coverage_summary": "Covered across corpus.", "citation_ids": ["C1"]}
                ],
                "frequent_methods": [
                    {"method": "BM25 + Dense RRF", "usage_context": "Baseline fusion.", "citation_ids": ["C1"]}
                ],
                "limited_coverage_areas": [],
                "underexplored_combinations": [],
                "future_research_questions": [],
            }
        if "comparisons" in prompt:
            return {
                "comparisons": [
                    {
                        "document_id": "",
                        "research_objective": "Compare retrieval pipelines",
                        "methodology": "Empirical benchmark",
                        "models_or_algorithms": "BM25, MiniLM, CrossEncoder",
                        "dataset_information": "MS MARCO, SciFact",
                        "evaluation_metrics": "Recall@5, MRR@10",
                        "reported_findings": "Hybrid RRF improves recall.",
                        "limitations": "English only",
                        "citation_ids": ["C1"],
                    }
                ]
            }
        if "entries" in prompt:
            return {
                "entries": [
                    {
                        "document_id": "",
                        "document_title": "Hybrid Retrieval Study",
                        "authors": "Elena Vance, Marcus Chen",
                        "publication_year": "2023",
                        "research_focus": "Hybrid sparse-dense retrieval",
                        "methodology": "RRF fusion",
                        "main_findings": "+14.2% Recall@5",
                        "important_developments": "Zero-training fusion",
                        "citation_ids": ["C1"],
                    }
                ]
            }
        return {}


def test_full_api_workflow(isolated_config):
    app = create_app(isolated_config)
    fake_llm = FakeLLMService()
    ext = app.extensions["query_nest"]
    ext["evidence_engine"].llm = fake_llm
    ext["claim_verifier"].llm = fake_llm
    ext["contradiction_lab"].llm = fake_llm
    ext["knowledge_graph"].llm = fake_llm
    ext["intelligence"].llm = fake_llm

    client = app.test_client()

    # 1. Home page & health
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200

    # 2. Load sample corpus
    load_res = client.post("/api/sample-corpus/load")
    assert load_res.status_code == 200
    docs = load_res.get_json()["documents"]
    assert len(docs) == 4

    # 3. Research Chat + follow-up turn
    chat_1 = client.post("/api/chat", json={"question": "How does Hybrid RRF compare?", "mode": "deep_research"})
    assert chat_1.status_code == 200
    c1_json = chat_1.get_json()
    assert c1_json["conversation_id"]
    assert len(c1_json["citations"]) >= 1

    chat_2 = client.post(
        "/api/chat",
        json={
            "question": "What about latency?",
            "conversation_id": c1_json["conversation_id"],
            "mode": "critical_review",
        },
    )
    assert chat_2.status_code == 200

    # 4. Claim verification
    ver_res = client.post(
        "/api/verify-claim",
        json={"claim": "Cross-encoder reranking has zero latency overhead."},
    )
    assert ver_res.status_code == 200
    assert ver_res.get_json()["verdict"] == "CONTRADICTED"

    # 5. Contradiction lab
    contra_res = client.post("/api/contradictions", json={})
    assert contra_res.status_code == 200
    assert "potential_contradictions" in contra_res.get_json()

    # 6. Knowledge graph
    kg_res = client.post("/api/knowledge-graph", json={})
    assert kg_res.status_code == 200
    assert kg_res.get_json()["stats"]["node_count"] >= 2

    # 7. Research intelligence
    assert client.post("/api/intelligence/gaps", json={}).status_code == 200
    assert client.post("/api/intelligence/methodologies", json={}).status_code == 200
    assert client.post("/api/intelligence/timeline", json={}).status_code == 200

    # 8. Document deletion
    first_doc_id = docs[0]["document_id"]
    del_res = client.delete(f"/api/documents/{first_doc_id}")
    assert del_res.status_code == 200
    assert len(del_res.get_json()["documents"]) == 3

    # 9. Empty question validation
    assert client.post("/api/chat", json={"question": "   "}).status_code == 400
