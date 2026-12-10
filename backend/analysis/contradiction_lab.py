"""Cross-document Contradiction Lab."""

from __future__ import annotations

import logging
from typing import Any

from backend.database import DatabaseManager
from backend.evidence import format_location, sample_corpus_chunks
from backend.services import LLMService

logger = logging.getLogger(__name__)


class ContradictionLab:
    """Detects and contextualizes potential contradictions across multiple uploaded documents."""

    def __init__(self, db: DatabaseManager, llm: LLMService) -> None:
        self.db = db
        self.llm = llm

    def analyze(
        self,
        document_ids: list[str] | None = None,
        topic_focus: str = "",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        corpus_sig = self.db.get_corpus_signature()
        if not document_ids and not topic_focus.strip() and not force_refresh:
            cached = self.db.get_cached_analysis("contradictions", corpus_sig)
            if cached is not None:
                return {**cached, "cached": True}

        docs, chunks = sample_corpus_chunks(self.db, document_ids=document_ids, max_total=24)
        if len(docs) < 2:
            return {
                "documents_analyzed": len(docs),
                "potential_contradictions": [],
                "message": (
                    "Cross-document contradiction analysis requires at least 2 indexed documents. "
                    "Upload another document or load the sample research collection."
                ),
                "cached": False,
            }

        chunk_by_cid = {c["citation_id"]: c for c in chunks}
        evidence_text = "\n\n---\n\n".join(
            f"[{c['citation_id']}] Document: {c['filename']} | {format_location(c)}\n{c['text']}"
            for c in chunks
        )

        focus_clause = (
            f"Focus especially on disagreements related to: {topic_focus.strip()}\n\n"
            if topic_focus.strip()
            else ""
        )

        system_instruction = (
            "You are Query Nest's Contradiction Lab. Identify statements across DIFFERENT documents "
            "that genuinely disagree on conclusions, metrics, recommendations, definitions, or methodology outcomes. "
            "Strict anti-false-positive rule: If documents simply address different topics or agree with each other, "
            "return an empty potential_contradictions array []. Do NOT invent conflicts where none exist. "
            "If a difference may arise from datasets, definitions, or experimental settings, "
            "label it 'potential contradiction' and explain the contextual difference."
        )
        prompt = (
            f"{focus_clause}"
            f"Analyze the following chunks from {len(docs)} documents:\n\n"
            f"{evidence_text}\n\n"
            "Return strict JSON:\n"
            "{\n"
            '  "summary": "Brief overview of cross-document agreement vs tension",\n'
            '  "potential_contradictions": [\n'
            "    {\n"
            '      "topic": "Concise topic name",\n'
            '      "conflict_type": "Genuine Conflict | Contextual / Methodological Difference | Potential Contradiction",\n'
            '      "is_genuine_conflict": false,\n'
            '      "citation_a": "C1",\n'
            '      "statement_a": "Claim or finding in Document A",\n'
            '      "citation_b": "C4",\n'
            '      "statement_b": "Conflicting or diverging claim in Document B",\n'
            '      "explanation": "Detailed explanation of the disagreement and whether datasets, definitions, or experimental setups explain it."\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        raw = self.llm.generate_json(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.15,
            max_output_tokens=3000,
        )

        validated: list[dict[str, Any]] = []
        for idx, item in enumerate(raw.get("potential_contradictions") or [], start=1):
            if not isinstance(item, dict):
                continue
            cid_a = str(item.get("citation_a") or "").strip().lstrip("[").rstrip("]")
            cid_b = str(item.get("citation_b") or "").strip().lstrip("[").rstrip("]")
            ch_a = chunk_by_cid.get(cid_a)
            ch_b = chunk_by_cid.get(cid_b)
            if not ch_a or not ch_b:
                continue
            if ch_a["document_id"] == ch_b["document_id"]:
                continue

            is_genuine = bool(item.get("is_genuine_conflict", False))
            conflict_type = str(item.get("conflict_type") or "").strip()
            if not conflict_type:
                conflict_type = (
                    "Genuine Conflict" if is_genuine else "Potential Contradiction"
                )

            validated.append(
                {
                    "id": f"conflict_{idx}",
                    "topic": str(item.get("topic") or "Cross-document divergence").strip(),
                    "conflict_type": conflict_type,
                    "is_genuine_conflict": is_genuine,
                    "document_a": {
                        "citation_id": ch_a["citation_id"],
                        "chunk_id": ch_a["chunk_id"],
                        "document_id": ch_a["document_id"],
                        "filename": ch_a["filename"],
                        "page_number": ch_a.get("page_number"),
                        "location": format_location(ch_a),
                        "statement": str(item.get("statement_a") or "").strip(),
                        "excerpt": ch_a["text"][:320] + ("..." if len(ch_a["text"]) > 320 else ""),
                        "full_text": ch_a["text"],
                    },
                    "document_b": {
                        "citation_id": ch_b["citation_id"],
                        "chunk_id": ch_b["chunk_id"],
                        "document_id": ch_b["document_id"],
                        "filename": ch_b["filename"],
                        "page_number": ch_b.get("page_number"),
                        "location": format_location(ch_b),
                        "statement": str(item.get("statement_b") or "").strip(),
                        "excerpt": ch_b["text"][:320] + ("..." if len(ch_b["text"]) > 320 else ""),
                        "full_text": ch_b["text"],
                    },
                    "explanation": str(item.get("explanation") or "").strip(),
                }
            )

        result = {
            "documents_analyzed": len(docs),
            "summary": str(raw.get("summary") or "").strip(),
            "potential_contradictions": validated,
            "cached": False,
        }
        if not document_ids and not topic_focus.strip():
            self.db.save_analysis("contradictions", corpus_sig, result)
        return result
