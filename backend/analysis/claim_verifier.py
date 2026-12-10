"""Closed-corpus Claim Verification Engine."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.database import DatabaseManager
from backend.evidence.evidence_engine import format_location
from backend.retrieval import HybridRetriever, RetrievedChunk
from backend.services import LLMService

logger = logging.getLogger(__name__)

VALID_VERDICTS = {
    "SUPPORTED",
    "PARTIALLY SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT EVIDENCE",
}


class ClaimVerifier:
    """Evaluates claims strictly against uploaded documents."""

    def __init__(
        self,
        db: DatabaseManager,
        retriever: HybridRetriever,
        llm: LLMService,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.llm = llm

    def verify_claim(
        self,
        claim: str,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        claim_clean = claim.strip()
        if not claim_clean:
            raise ValueError("Claim cannot be empty.")

        docs = self.db.list_documents(status="indexed")
        if not docs:
            return {
                "claim": claim_clean,
                "verdict": "INSUFFICIENT EVIDENCE",
                "confidence": "LOW",
                "confidence_explanation": "No indexed documents exist in the corpus.",
                "explanation": "Upload or load research documents before verifying claims.",
                "context_comparison": "",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "source_documents": [],
                "scope_note": "Closed-corpus verification against uploaded Query Nest documents only.",
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }

        # Dual-angle retrieval: direct match + counter-evidence/caveat match
        res_direct = self.retriever.retrieve(
            query=claim_clean, top_k=6, document_ids=document_ids or None
        )
        res_counter = self.retriever.retrieve(
            query=f"{claim_clean} limitation caveat exception contradict however fail",
            top_k=5,
            document_ids=document_ids or None,
        )

        merged_map: dict[str, RetrievedChunk] = {}
        ordered_chunks: list[RetrievedChunk] = []
        for chunk in res_direct.chunks + res_counter.chunks:
            if chunk.chunk_id not in merged_map:
                merged_map[chunk.chunk_id] = chunk
                ordered_chunks.append(chunk)

        for idx, ch in enumerate(ordered_chunks[:10], start=1):
            ch.citation_id = f"C{idx}"
        evidence_chunks = ordered_chunks[:10]

        if not evidence_chunks:
            result = {
                "confidence": "LOW",
                "confidence_explanation": "No passages in the uploaded corpus matched the claim.",
                "explanation": "Insufficient evidence in the uploaded document collection to evaluate this claim.",
                "context_comparison": "No relevant contexts were retrieved.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "source_documents": [],
                "scope_note": "Closed-corpus verification against uploaded Query Nest documents only.",
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }
            return self.db.save_claim_verification(claim_clean, "INSUFFICIENT EVIDENCE", result)

        chunk_by_cid = {c.citation_id: c for c in evidence_chunks}
        evidence_text = "\n\n---\n\n".join(
            f"[{c.citation_id}] {c.filename} ({format_location(c)})\n{c.text}"
            for c in evidence_chunks
        )

        system_instruction = (
            "You are Query Nest's closed-corpus Claim Verification Engine. "
            "Verify the user's claim ONLY against the supplied evidence chunks [C1]..[Cn]. "
            "Never use external knowledge to mark a claim supported. "
            "Verdict definitions:\n"
            "- SUPPORTED: Directly backed by retrieved evidence without material contradiction.\n"
            "- PARTIALLY SUPPORTED: Some substantive parts/conditions of the claim are supported while other parts are contradicted, qualified, or conditional.\n"
            "- CONTRADICTED: The central claim is directly refuted under the same settings/concepts studied in the corpus.\n"
            "- INSUFFICIENT EVIDENCE: Key entities, hardware, domains, or metrics referenced in the claim are not covered in the uploaded documents (do NOT mark CONTRADICTED merely because a different setting like CPU was tested when the claim asks about untested hardware like GPUs)."
        )
        prompt = (
            f"Claim to verify:\n\"{claim_clean}\"\n\n"
            f"Retrieved Evidence Chunks:\n{evidence_text}\n\n"
            "Analyze supporting passages, contradicting or qualifying passages, and differences in conditions/datasets.\n"
            "Return strict JSON:\n"
            "{\n"
            '  "verdict": "SUPPORTED | PARTIALLY SUPPORTED | CONTRADICTED | INSUFFICIENT EVIDENCE",\n'
            '  "confidence": "HIGH | MEDIUM | LOW",\n'
            '  "confidence_explanation": "Why evidence strength is high, medium, or low based on source coverage and consistency",\n'
            '  "explanation": "Clear synthesis explaining the verdict using [C1], [C2] tags",\n'
            '  "context_comparison": "Compare experimental conditions, tasks, or datasets across sources",\n'
            '  "supporting_evidence": [{"citation_id": "C1", "point": "What this passage supports"}],\n'
            '  "contradicting_evidence": [{"citation_id": "C2", "point": "What this passage contradicts or qualifies"}]\n'
            "}"
        )

        raw = self.llm.generate_json(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.1,
            max_output_tokens=2600,
        )

        verdict = str(raw.get("verdict") or "INSUFFICIENT EVIDENCE").upper().strip()
        if verdict not in VALID_VERDICTS:
            verdict = "INSUFFICIENT EVIDENCE"

        confidence = str(raw.get("confidence") or "MEDIUM").upper().strip()
        if confidence not in {"HIGH", "MEDIUM", "LOW"}:
            confidence = "MEDIUM"

        def _bind_evidence(items: Any) -> list[dict[str, Any]]:
            bound: list[dict[str, Any]] = []
            if not isinstance(items, list):
                return bound
            for item in items:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("citation_id") or "").strip().lstrip("[").rstrip("]")
                ch = chunk_by_cid.get(cid)
                if not ch:
                    continue
                bound.append(
                    {
                        "citation_id": ch.citation_id,
                        "chunk_id": ch.chunk_id,
                        "document_id": ch.document_id,
                        "filename": ch.filename,
                        "document_title": ch.document_title or ch.filename,
                        "page_number": ch.page_number,
                        "sheet_name": ch.sheet_name,
                        "location": format_location(ch),
                        "point": str(item.get("point") or "").strip(),
                        "excerpt": ch.excerpt,
                        "full_text": ch.text,
                    }
                )
            return bound

        supporting = _bind_evidence(raw.get("supporting_evidence"))
        contradicting = _bind_evidence(raw.get("contradicting_evidence"))

        seen_docs: dict[str, dict[str, Any]] = {}
        for item in supporting + contradicting:
            did = item["document_id"]
            if did not in seen_docs:
                seen_docs[did] = {
                    "document_id": did,
                    "filename": item["filename"],
                    "pages": [],
                }
            if item["page_number"] is not None and item["page_number"] not in seen_docs[did]["pages"]:
                seen_docs[did]["pages"].append(item["page_number"])

        result_payload = {
            "confidence": confidence,
            "confidence_explanation": str(raw.get("confidence_explanation") or "").strip(),
            "explanation": str(raw.get("explanation") or "").strip(),
            "context_comparison": str(raw.get("context_comparison") or "").strip(),
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "source_documents": list(seen_docs.values()),
            "scope_note": "Closed-corpus verification against uploaded Query Nest documents only.",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
        return self.db.save_claim_verification(claim_clean, verdict, result_payload)
