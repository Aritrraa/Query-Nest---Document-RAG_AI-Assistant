"""Research Intelligence: Research Gap Explorer, Methodology Comparison, and Research Timeline."""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.database import DatabaseManager
from backend.evidence import format_location, sample_corpus_chunks
from backend.services import LLMService

logger = logging.getLogger(__name__)


def _extract_year_int(date_str: str | None) -> int | None:
    if not date_str:
        return None
    m = re.search(r"\b(19\d\d|20[0-2]\d)\b", str(date_str))
    return int(m.group(1)) if m else None


class ResearchIntelligenceService:
    """Provides Research Gap Explorer, Methodology Comparison, and Research Timeline."""

    def __init__(self, db: DatabaseManager, llm: LLMService) -> None:
        self.db = db
        self.llm = llm

    def _bind_citation_ids(
        self, cids: Any, chunk_by_cid: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        bound: list[dict[str, Any]] = []
        if not isinstance(cids, list):
            return bound
        seen: set[str] = set()
        for raw in cids:
            cid = str(raw).strip().lstrip("[").rstrip("]")
            if cid in seen or cid not in chunk_by_cid:
                continue
            seen.add(cid)
            ch = chunk_by_cid[cid]
            bound.append(
                {
                    "citation_id": cid,
                    "chunk_id": ch["chunk_id"],
                    "document_id": ch["document_id"],
                    "filename": ch["filename"],
                    "document_title": ch.get("document_title") or ch["filename"],
                    "page_number": ch.get("page_number"),
                    "location": format_location(ch),
                    "excerpt": ch["text"][:300] + ("..." if len(ch["text"]) > 300 else ""),
                    "full_text": ch["text"],
                }
            )
        return bound

    # ------------------------------------------------------------------
    # 1. Research Gap Explorer
    # ------------------------------------------------------------------
    def analyze_gaps(
        self, document_ids: list[str] | None = None, force_refresh: bool = False
    ) -> dict[str, Any]:
        corpus_sig = self.db.get_corpus_signature()
        if not document_ids and not force_refresh:
            cached = self.db.get_cached_analysis("research_gaps", corpus_sig)
            if cached is not None:
                return {**cached, "cached": True}

        docs, chunks = sample_corpus_chunks(self.db, document_ids=document_ids, max_per_doc=4)
        if not docs:
            return {
                "documents_analyzed": 0,
                "scope_disclaimer": "Potential gaps identified within the uploaded document collection only — not proof of field-wide novelty.",
                "repeated_limitations": [],
                "high_attention_topics": [],
                "frequent_methods": [],
                "limited_coverage_areas": [],
                "underexplored_combinations": [],
                "future_research_questions": [],
                "cached": False,
            }

        chunk_by_cid = {c["citation_id"]: c for c in chunks}
        evidence_text = "\n\n---\n\n".join(
            f"[{c['citation_id']}] {c['filename']} ({format_location(c)})\n{c['text']}"
            for c in chunks
        )

        prompt = (
            f"Analyze these {len(docs)} uploaded documents to map research coverage and potential gaps "
            "WITHIN THIS COLLECTION ONLY.\n\n"
            f"Evidence Chunks:\n{evidence_text}\n\n"
            "Return strict JSON:\n"
            "{\n"
            '  "repeated_limitations": [{"limitation": "...", "observation": "...", "citation_ids": ["C1"]}],\n'
            '  "high_attention_topics": [{"topic": "...", "coverage_summary": "...", "citation_ids": ["C1", "C2"]}],\n'
            '  "frequent_methods": [{"method": "...", "usage_context": "...", "citation_ids": ["C1"]}],\n'
            '  "limited_coverage_areas": [{"area": "...", "evidence_note": "...", "citation_ids": ["C2"]}],\n'
            '  "underexplored_combinations": [{"combination": "...", "rationale": "...", "citation_ids": ["C1", "C3"]}],\n'
            '  "future_research_questions": [{"question": "...", "grounded_motivation": "...", "citation_ids": ["C1"]}]\n'
            "}"
        )

        raw = self.llm.generate_json(
            prompt=prompt,
            system_instruction=(
                "You are a careful research intelligence analyst. Identify patterns, repeated limitations, "
                "and potential gaps strictly observed inside the uploaded collection. Do not claim global novelty."
            ),
            temperature=0.15,
            max_output_tokens=3000,
        )

        def _enrich(items: Any) -> list[dict[str, Any]]:
            if not isinstance(items, list):
                return []
            out: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                enriched = dict(item)
                enriched["citations"] = self._bind_citation_ids(
                    item.get("citation_ids"), chunk_by_cid
                )
                out.append(enriched)
            return out

        result = {
            "documents_analyzed": len(docs),
            "scope_disclaimer": (
                "Potential gaps observed within the uploaded document collection only — "
                "not proof of field-wide novelty across external literature."
            ),
            "repeated_limitations": _enrich(raw.get("repeated_limitations")),
            "high_attention_topics": _enrich(raw.get("high_attention_topics")),
            "frequent_methods": _enrich(raw.get("frequent_methods")),
            "limited_coverage_areas": _enrich(raw.get("limited_coverage_areas")),
            "underexplored_combinations": _enrich(raw.get("underexplored_combinations")),
            "future_research_questions": _enrich(raw.get("future_research_questions")),
            "cached": False,
        }
        if not document_ids:
            self.db.save_analysis("research_gaps", corpus_sig, result)
        return result

    # ------------------------------------------------------------------
    # 2. Methodology Comparison
    # ------------------------------------------------------------------
    def compare_methodologies(
        self, document_ids: list[str] | None = None, force_refresh: bool = False
    ) -> dict[str, Any]:
        corpus_sig = self.db.get_corpus_signature()
        if not document_ids and not force_refresh:
            cached = self.db.get_cached_analysis("methodology_comparison", corpus_sig)
            if cached is not None:
                return {**cached, "cached": True}

        docs, chunks = sample_corpus_chunks(self.db, document_ids=document_ids, max_per_doc=5)
        if not docs:
            return {"documents_analyzed": 0, "comparisons": [], "cached": False}

        chunk_by_cid = {c["citation_id"]: c for c in chunks}
        doc_lookup = {d["document_id"]: d for d in docs}
        evidence_text = "\n\n---\n\n".join(
            f"[{c['citation_id']}] doc_id={c['document_id']} | filename={c['filename']} | "
            f"title={c.get('document_title') or c['filename']} ({format_location(c)})\n{c['text']}"
            for c in chunks
        )

        prompt = (
            "Extract a structured methodology comparison entry for EACH document represented below. "
            "Keep each field concise (1-2 short sentences, no unescaped double quotes). "
            "If a detail (e.g., dataset or metrics) is not explicitly stated in a document, write 'Not specified in uploaded text'.\n\n"
            f"Document Chunks:\n{evidence_text}\n\n"
            "Return strict JSON:\n"
            "{\n"
            '  "comparisons": [\n'
            "    {\n"
            '      "document_id": "exact doc_id from above",\n'
            '      "research_objective": "...",\n'
            '      "methodology": "...",\n'
            '      "models_or_algorithms": "...",\n'
            '      "dataset_information": "...",\n'
            '      "evaluation_metrics": "...",\n'
            '      "reported_findings": "...",\n'
            '      "limitations": "...",\n'
            '      "citation_ids": ["C1", "C2"]\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        raw = self.llm.generate_json(prompt=prompt, temperature=0.1, max_output_tokens=3200)
        rows: list[dict[str, Any]] = []
        for entry in raw.get("comparisons") or []:
            if not isinstance(entry, dict):
                continue
            did = str(entry.get("document_id") or "").strip()
            doc_meta = doc_lookup.get(did)
            citations = self._bind_citation_ids(entry.get("citation_ids"), chunk_by_cid)
            if not doc_meta and citations:
                did = citations[0]["document_id"]
                doc_meta = doc_lookup.get(did)
            if not doc_meta:
                continue
            rows.append(
                {
                    "document_id": doc_meta["document_id"],
                    "filename": doc_meta["filename"],
                    "document_title": doc_meta.get("document_title") or doc_meta["filename"],
                    "publication_date": doc_meta.get("publication_date") or "Not specified",
                    "research_objective": str(entry.get("research_objective") or "Not specified"),
                    "methodology": str(entry.get("methodology") or "Not specified"),
                    "models_or_algorithms": str(entry.get("models_or_algorithms") or "Not specified"),
                    "dataset_information": str(entry.get("dataset_information") or "Not specified"),
                    "evaluation_metrics": str(entry.get("evaluation_metrics") or "Not specified"),
                    "reported_findings": str(entry.get("reported_findings") or "Not specified"),
                    "limitations": str(entry.get("limitations") or "Not specified"),
                    "citations": citations,
                }
            )

        result = {
            "documents_analyzed": len(docs),
            "comparisons": rows,
            "cached": False,
        }
        if not document_ids:
            self.db.save_analysis("methodology_comparison", corpus_sig, result)
        return result

    # ------------------------------------------------------------------
    # 3. Research Timeline
    # ------------------------------------------------------------------
    def build_timeline(
        self, document_ids: list[str] | None = None, force_refresh: bool = False
    ) -> dict[str, Any]:
        corpus_sig = self.db.get_corpus_signature()
        if not document_ids and not force_refresh:
            cached = self.db.get_cached_analysis("timeline", corpus_sig)
            if cached is not None:
                return {**cached, "cached": True}

        docs, chunks = sample_corpus_chunks(self.db, document_ids=document_ids, max_per_doc=4)
        if not docs:
            return {"documents_analyzed": 0, "timeline": [], "cached": False}

        chunk_by_cid = {c["citation_id"]: c for c in chunks}
        doc_lookup = {d["document_id"]: d for d in docs}
        evidence_text = "\n\n---\n\n".join(
            f"[{c['citation_id']}] doc_id={c['document_id']} | filename={c['filename']} | "
            f"metadata_title={c.get('document_title')} | metadata_author={c.get('author')} | "
            f"metadata_date={c.get('publication_date')}\n{c['text']}"
            for c in chunks
        )

        prompt = (
            "Build a chronological research timeline entry for EACH document below. "
            "Keep each field concise (1-2 short sentences, no unescaped double quotes).\n"
            "CRITICAL RULE: Never invent or guess a missing publication date. "
            "Only report a publication year if explicitly present in metadata or document text; otherwise return null.\n\n"
            f"Document Chunks:\n{evidence_text}\n\n"
            "Return strict JSON:\n"
            "{\n"
            '  "entries": [\n'
            "    {\n"
            '      "document_id": "exact doc_id",\n'
            '      "document_title": "...",\n'
            '      "authors": "Extracted author names or Not specified",\n'
            '      "publication_year": "YYYY or null if absent",\n'
            '      "research_focus": "...",\n'
            '      "methodology": "...",\n'
            '      "main_findings": "...",\n'
            '      "important_developments": "...",\n'
            '      "citation_ids": ["C1"]\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        raw = self.llm.generate_json(prompt=prompt, temperature=0.1, max_output_tokens=3000)
        timeline_items: list[dict[str, Any]] = []
        for entry in raw.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            did = str(entry.get("document_id") or "").strip()
            doc_meta = doc_lookup.get(did)
            citations = self._bind_citation_ids(entry.get("citation_ids"), chunk_by_cid)
            if not doc_meta and citations:
                did = citations[0]["document_id"]
                doc_meta = doc_lookup.get(did)
            if not doc_meta:
                continue

            meta_year = _extract_year_int(doc_meta.get("publication_date"))
            llm_year = _extract_year_int(entry.get("publication_year"))
            resolved_year = meta_year or llm_year
            date_source = (
                "metadata"
                if meta_year
                else ("extracted_from_text" if llm_year else "not_specified")
            )

            timeline_items.append(
                {
                    "document_id": doc_meta["document_id"],
                    "filename": doc_meta["filename"],
                    "document_title": str(entry.get("document_title") or doc_meta.get("document_title") or doc_meta["filename"]),
                    "authors": str(entry.get("authors") or doc_meta.get("author") or "Not specified"),
                    "publication_year": str(resolved_year) if resolved_year else "Undated",
                    "sort_year": resolved_year if resolved_year else 9999,
                    "date_source": date_source,
                    "research_focus": str(entry.get("research_focus") or ""),
                    "methodology": str(entry.get("methodology") or ""),
                    "main_findings": str(entry.get("main_findings") or ""),
                    "important_developments": str(entry.get("important_developments") or ""),
                    "citations": citations,
                }
            )

        timeline_items.sort(key=lambda x: (x["sort_year"], x["document_title"].lower()))
        result = {
            "documents_analyzed": len(docs),
            "timeline": timeline_items,
            "cached": False,
        }
        if not document_ids:
            self.db.save_analysis("timeline", corpus_sig, result)
        return result
