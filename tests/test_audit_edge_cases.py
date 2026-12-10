"""Comprehensive engineering audit tests covering real PDF upload, restart persistence,
error resilience, all 4 claim verdicts, KG validation, contradiction filtering, and security."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import docx
import pandas as pd
import pytest

from app import create_app
from backend.services.llm_service import (
    LLMRateLimitError,
    LLMService,
    LLMServiceError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from config import Config


def _build_minimal_text_pdf(title: str, page_texts: list[str]) -> bytes:
    """Construct a valid multi-page PDF byte stream with embedded Helvetica text and Info title."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = 2  # placeholder index
    objects.append(b"")  # reserve slot for Pages object

    page_ids: list[int] = []
    for txt in page_texts:
        safe = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 50 720 Td ({safe}) Tj ET".encode("latin-1", "replace")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        pid = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(pid)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))
    safe_title = title.replace("(", "\\(").replace(")", "\\)")
    info_id = add_obj(f"<< /Title ({safe_title}) /Author (Audit Author) /CreationDate (D:20240501) >>".encode("latin-1"))

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R /Info {info_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def test_multiformat_upload_and_restart_persistence(isolated_config, tmp_path: Path):
    # Prepare PDF, DOCX, XLSX, and TXT files
    pdf_bytes = _build_minimal_text_pdf(
        "Neural Evidence Study",
        [
            "Page one introduces hybrid dense and BM25 retrieval on scientific documents.",
            "Page two reports 0.89 Recall@5 using ChromaDB cosine vectors and CrossEncoder reranking.",
        ],
    )

    docx_buf = io.BytesIO()
    d = docx.Document()
    d.core_properties.title = "DOCX Synthesis Notes"
    d.add_heading("Evaluation", level=1)
    d.add_paragraph("Long-context stuffing degrades once inputs exceed 35000 tokens.")
    d.save(docx_buf)
    docx_buf.seek(0)

    xlsx_buf = io.BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        pd.DataFrame([{"Method": "Hybrid", "Recall5": 0.89}]).to_excel(writer, sheet_name="Scores", index=False)
        pd.DataFrame([{"Risk": "Empty PDF", "Action": "Reject cleanly"}]).to_excel(writer, sheet_name="Risks", index=False)
    xlsx_buf.seek(0)

    txt_bytes = b"Title: TXT Protocol\nPublished: 2025-02-01\n\nCitations must map to SQLite chunk IDs."

    app1 = create_app(isolated_config)
    client1 = app1.test_client()
    res = client1.post(
        "/api/documents/upload",
        data={
            "file": [
                (io.BytesIO(pdf_bytes), "evidence.pdf"),
                (docx_buf, "notes.docx"),
                (xlsx_buf, "bench.xlsx"),
                (io.BytesIO(txt_bytes), "protocol.txt"),
            ]
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    payload = res.get_json()
    assert len(payload["uploaded"]) == 4
    assert payload["errors"] == []

    # Persist a conversation before simulated Flask restart
    db1 = app1.extensions["query_nest"]["db"]
    conv = db1.create_conversation("Persisted Session")
    db1.add_message(conv["conversation_id"], "user", "What is Recall@5?", mode="direct")
    db1.add_message(conv["conversation_id"], "assistant", "Recall@5 is 0.89 [C1].", mode="direct")
    expected_vectors = app1.extensions["query_nest"]["retriever"].count_vectors()
    assert expected_vectors >= 5

    # Simulate full Flask restart pointing to the exact same SQLite + ChromaDB directories
    app2 = create_app(isolated_config)
    client2 = app2.test_client()
    docs_after = client2.get("/api/documents").get_json()["documents"]
    assert len(docs_after) == 4
    assert app2.extensions["query_nest"]["retriever"].count_vectors() == expected_vectors
    convs_after = client2.get("/api/conversations").get_json()["conversations"]
    assert any(c["conversation_id"] == conv["conversation_id"] for c in convs_after)
    msgs_after = client2.get(f"/api/conversations/{conv['conversation_id']}/messages").get_json()["messages"]
    assert len(msgs_after) == 2


def test_upload_validation_empty_unsupported_and_413(isolated_config):
    class SmallLimitConfig(isolated_config):
        MAX_CONTENT_LENGTH = 512  # 512 bytes for 413 test

    app = create_app(SmallLimitConfig)
    client = app.test_client()

    # Empty 0-byte upload rejected
    res_empty = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b""), "empty.txt")},
        content_type="multipart/form-data",
    )
    assert res_empty.status_code == 400
    assert "empty" in res_empty.get_json()["errors"][0].lower()

    # Unsupported extension rejected
    res_bad = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b"hello"), "malware.exe")},
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400
    assert "unsupported" in res_bad.get_json()["errors"][0].lower()

    # Oversized upload returns JSON 413
    res_413 = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b"A" * 2048), "big.txt")},
        content_type="multipart/form-data",
    )
    assert res_413.status_code == 413
    assert "exceeds the maximum limit" in res_413.get_json()["error"]


def test_llm_error_handling_missing_invalid_quota_timeout_malformed(isolated_config):
    from google.genai import errors as genai_errors

    # 1. Missing API key -> 503 on chat/verify
    app = create_app(isolated_config)
    app.extensions["query_nest"]["ingestion"].load_sample_corpus(Config.SAMPLE_CORPUS_DIR)
    client = app.test_client()
    r_missing = client.post("/api/chat", json={"question": "Compare hybrid retrieval"})
    assert r_missing.status_code == 503
    assert r_missing.get_json()["error_type"] == "llm_unavailable"

    # Knowledge Graph gracefully falls back to deterministic NLP when key is missing
    r_kg = client.post("/api/knowledge-graph", json={})
    assert r_kg.status_code == 200
    assert r_kg.get_json()["extraction_mode"] == "nlp_fallback+networkx"

    # 2. Invalid key (403), Quota (429), Timeout, and Malformed JSON in LLMService
    svc = LLMService(api_key="fake-key", model_name="gemini-3.5-flash-lite")

    mock_client = MagicMock()
    svc._client = mock_client

    # 403 -> LLMUnavailableError
    err_403 = genai_errors.APIError(403, {"error": {"message": "API key invalid"}})
    mock_client.models.generate_content.side_effect = err_403
    with pytest.raises(LLMUnavailableError):
        svc.generate_text("hello")

    # 429 -> LLMRateLimitError
    err_429 = genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
    mock_client.models.generate_content.side_effect = err_429
    with pytest.raises(LLMRateLimitError):
        svc.generate_text("hello")

    # TimeoutError -> LLMTimeoutError
    mock_client.models.generate_content.side_effect = TimeoutError("deadline")
    with pytest.raises(LLMTimeoutError):
        svc.generate_text("hello")

    # dirtyjson recovery on trailing comma / slightly malformed JSON
    mock_client.models.generate_content.side_effect = None
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text='{"verdict": "SUPPORTED", "confidence": "HIGH",}'
    )
    parsed = svc.generate_json("verify")
    assert parsed["verdict"] == "SUPPORTED"

    # Totally unparseable JSON across primary + fallback -> LLMServiceError
    mock_client.models.generate_content.return_value = SimpleNamespace(text="not json at all {{{")
    with pytest.raises(LLMServiceError):
        svc.generate_json("verify")


def test_claim_four_verdicts_and_contradiction_false_positive_guard(isolated_config):
    app = create_app(isolated_config)
    client = app.test_client()

    # Empty corpus returns INSUFFICIENT EVIDENCE cleanly without LLM call
    res_empty = client.post("/api/verify-claim", json={"claim": "Anything"})
    assert res_empty.status_code == 200
    assert res_empty.get_json()["verdict"] == "INSUFFICIENT EVIDENCE"

    app.extensions["query_nest"]["ingestion"].load_sample_corpus(Config.SAMPLE_CORPUS_DIR)

    class VerdictRouterLLM:
        is_configured = True
        model_name = "stub"

        def generate_json(self, prompt: str, **_kw):
            if "potential_contradictions" in prompt:
                # Simulate same-document pseudo-conflict + cross-document valid conflict
                return {
                    "summary": "Mixed findings.",
                    "potential_contradictions": [
                        {
                            "topic": "Invalid same-doc check",
                            "is_genuine_conflict": True,
                            "citation_a": "C1",
                            "statement_a": "A",
                            "citation_b": "C1",
                            "statement_b": "B",
                            "explanation": "Same chunk should be filtered out.",
                        },
                        {
                            "topic": "Fabricated citation check",
                            "is_genuine_conflict": True,
                            "citation_a": "C1",
                            "statement_a": "A",
                            "citation_b": "C999",
                            "statement_b": "B",
                            "explanation": "Fabricated chunk should be filtered out.",
                        },
                    ],
                }
            if "relationships" in prompt:
                return {
                    "entities": [{"name": "BM25", "type": "Algorithm", "citation_ids": ["C1"]}],
                    "relationships": [
                        {
                            "source": "BM25",
                            "target": "HallucinatedNode",
                            "relation": "USES",
                            "citation_id": "C999",
                            "evidence_note": "Should be rejected because C999 does not exist.",
                            "inferred": False,
                        }
                    ],
                }
            if "Claim to verify" in prompt:
                if "SUPPORTED_CASE" in prompt:
                    v = "SUPPORTED"
                elif "PARTIAL_CASE" in prompt:
                    v = "PARTIALLY SUPPORTED"
                elif "CONTRADICTED_CASE" in prompt:
                    v = "CONTRADICTED"
                else:
                    v = "INSUFFICIENT EVIDENCE"
                return {
                    "verdict": v,
                    "confidence": "MEDIUM",
                    "confidence_explanation": "Checked.",
                    "explanation": "Evaluated [C1].",
                    "context_comparison": "Compared.",
                    "supporting_evidence": [{"citation_id": "C1", "point": "P1"}] if v in {"SUPPORTED", "PARTIALLY SUPPORTED"} else [],
                    "contradicting_evidence": [{"citation_id": "C1", "point": "P2"}] if v in {"CONTRADICTED", "PARTIALLY SUPPORTED"} else [],
                }
            return {}

    stub = VerdictRouterLLM()
    ext = app.extensions["query_nest"]
    ext["claim_verifier"].llm = stub
    ext["contradiction_lab"].llm = stub
    ext["knowledge_graph"].llm = stub

    for tag, expected in [
        ("SUPPORTED_CASE", "SUPPORTED"),
        ("PARTIAL_CASE", "PARTIALLY SUPPORTED"),
        ("CONTRADICTED_CASE", "CONTRADICTED"),
        ("INSUFFICIENT_CASE", "INSUFFICIENT EVIDENCE"),
    ]:
        r = client.post("/api/verify-claim", json={"claim": f"{tag}: test claim"})
        assert r.status_code == 200
        assert r.get_json()["verdict"] == expected

    # Contradiction Lab rejects same-doc and fabricated-citation false positives
    contra = client.post("/api/contradictions", json={"force_refresh": True}).get_json()
    assert contra["potential_contradictions"] == []

    # Knowledge Graph rejects edges whose citation_id does not exist
    kg = client.post("/api/knowledge-graph", json={"force_refresh": True}).get_json()
    assert kg["stats"]["edge_count"] == 0
    assert kg["stats"]["node_count"] == 1


def test_xss_sanitization_present_in_frontend():
    html = Path("frontend/templates/index.html").read_text(encoding="utf-8")
    landing = Path("frontend/templates/landing.html").read_text(encoding="utf-8")
    js = Path("frontend/static/js/app.js").read_text(encoding="utf-8")
    assert "dompurify" in html.lower()
    assert "DOMPurify.sanitize" in js
    assert "escapeHtml" in js
    assert "Research with" in landing


def test_workspace_route_and_masked_settings_api(isolated_config):
    class SecretConfig(isolated_config):
        GEMINI_API_KEY = "TEST_DUMMY_KEY_NEVER_EXPOSE_9999"

    app = create_app(SecretConfig)
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/workspace").status_code == 200

    res = client.get("/api/settings")
    assert res.status_code == 200
    data = res.get_json()
    assert data["llm_configured"] is True
    assert "TEST_DUMMY_KEY_NEVER_EXPOSE" not in str(data)
    assert data["api_key_masked"].endswith("9999")

    upd = client.post(
        "/api/settings",
        json={
            "llm_model": "gemini-3.5-flash",
            "use_reranker": False,
            "default_chat_mode": "deep_research",
            "researcher_name": "Dr. A. Vance",
        },
    )
    assert upd.status_code == 200
    u_data = upd.get_json()
    assert u_data["llm_model"] == "gemini-3.5-flash"
    assert u_data["use_reranker"] is False
    assert u_data["researcher_name"] == "Dr. A. Vance"

    # Invalid model returns 400
    assert client.post("/api/settings", json={"llm_model": "invalid-model"}).status_code == 400


def test_model_consistency_and_empty_conversation_prevention(isolated_config):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from google.genai import errors as genai_errors

    # 1. Transient fallback must not overwrite configured model across /api/health & /api/settings
    svc = LLMService(api_key="fake-key", model_name="gemini-3.5-flash-lite")
    mock_client = MagicMock()
    svc._client = mock_client
    err_503 = genai_errors.APIError(503, {"error": {"message": "Temporarily unavailable"}})
    mock_client.models.generate_content.side_effect = [
        err_503,
        err_503,
        SimpleNamespace(text="OK"),
    ]
    assert svc.generate_text("ping") == "OK"
    assert svc.model_name == "gemini-3.5-flash-lite"
    assert svc.last_used_model == "gemini-flash-lite-latest"

    # 2. Failed chat or missing-docs chat must not leave empty conversations; clear_conversation deletes empty shell
    app = create_app(isolated_config)
    client = app.test_client()

    # No documents indexed yet -> returns answer guidance without persisting empty conversation
    no_doc_res = client.post("/api/chat", json={"question": "Any findings?"})
    assert no_doc_res.status_code == 200
    assert client.get("/api/conversations").get_json()["conversations"] == []

    # Failed LLM call after docs exist -> 503 and still no empty conversation persisted
    app.extensions["query_nest"]["ingestion"].load_sample_corpus(Config.SAMPLE_CORPUS_DIR)
    err_res = client.post("/api/chat", json={"question": "Compare hybrid retrieval"})
    assert err_res.status_code == 503
    assert client.get("/api/conversations").get_json()["conversations"] == []

    # Legitimate conversation shows in list and disappears cleanly when cleared
    db = app.extensions["query_nest"]["db"]
    conv = db.create_conversation("Valid Session")
    db.add_message(conv["conversation_id"], "user", "Question", mode="direct")
    db.add_message(conv["conversation_id"], "assistant", "Answer", mode="direct")
    convs = client.get("/api/conversations").get_json()["conversations"]
    assert len(convs) == 1
    assert convs[0]["message_count"] == 2

    del_res = client.delete(f"/api/conversations/{conv['conversation_id']}")
    assert del_res.status_code == 200
    assert client.get("/api/conversations").get_json()["conversations"] == []
