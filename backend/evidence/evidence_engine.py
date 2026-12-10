"""Core Evidence Engine powering grounded Research Chat, citation validation, and summaries."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from backend.database import DatabaseManager
from backend.retrieval import HybridRetriever, RetrievalResult, RetrievedChunk
from backend.services import LLMService

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(r"\[C(\d+)\]")
_GROUPED_CITATION_RE = re.compile(r"\[((?:C\d+\s*[,;]\s*)+C\d+)\]")


def _expand_grouped_citations(text: str) -> str:
    def _split(m: re.Match[str]) -> str:
        parts = [p.strip() for p in re.split(r"[,;]", m.group(1)) if p.strip()]
        return " ".join(f"[{p}]" for p in parts)

    return _GROUPED_CITATION_RE.sub(_split, text)


def sample_corpus_chunks(
    db: DatabaseManager,
    document_ids: list[str] | None = None,
    max_per_doc: int | None = None,
    max_total: int = 24,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select evenly distributed representative chunks across indexed documents."""
    docs = db.list_documents(status="indexed")
    if document_ids:
        allowed = set(document_ids)
        docs = [d for d in docs if d["document_id"] in allowed]
    if not docs:
        return [], []

    per_doc = max_per_doc if max_per_doc is not None else max(2, min(6, max_total // max(1, len(docs))))
    selected: list[dict[str, Any]] = []
    cid_counter = 1
    for doc in docs:
        doc_chunks = db.get_chunks(document_ids=[doc["document_id"]])
        if not doc_chunks:
            continue
        if len(doc_chunks) <= per_doc:
            picked = doc_chunks
        else:
            step = (len(doc_chunks) - 1) / max(1, per_doc - 1)
            indices = sorted({round(i * step) for i in range(per_doc)})
            picked = [doc_chunks[i] for i in indices]
        for ch in picked:
            item = dict(ch)
            item["citation_id"] = f"C{cid_counter}"
            selected.append(item)
            cid_counter += 1
    return docs, selected

_MODE_GUIDANCE = {
    "direct": (
        "Mode: DIRECT ANSWER. Provide a clear, concise, evidence-backed answer in 2-4 focused paragraphs "
        "or crisp bullet points. Cite every factual claim using [C1], [C2], etc."
    ),
    "deep_research": (
        "Mode: DEEP RESEARCH. Provide a comprehensive multi-document synthesis. Compare findings, "
        "methodologies, metrics, and nuances across all relevant sources. Cite specific chunks with [C1], [C2], etc."
    ),
    "critical_review": (
        "Mode: CRITICAL REVIEW. Critically evaluate assumptions, experimental design, dataset constraints, "
        "limitations, potential biases, and the overall strength of evidence across the retrieved sources. "
        "Support every critique with [C1], [C2], etc."
    ),
}


def format_location(chunk: RetrievedChunk | dict[str, Any]) -> str:
    if isinstance(chunk, RetrievedChunk):
        sheet = chunk.sheet_name
        page = chunk.page_number
        heading = chunk.section_heading
    else:
        sheet = chunk.get("sheet_name")
        page = chunk.get("page_number")
        heading = chunk.get("section_heading")

    parts: list[str] = []
    if sheet:
        parts.append(f"Sheet '{sheet}'")
    elif page is not None:
        parts.append(f"Page {page}")
    if heading and heading not in parts:
        parts.append(heading[:60])
    return " · ".join(parts) if parts else "Document Body"


def validate_and_bind_citations(
    raw_text: str,
    retrieved_chunks: list[RetrievedChunk],
    extra_cited_ids: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """
    Ensure every citation marker in LLM output resolves to an actual retrieved chunk.
    Returns (sanitized_text, used_citations, stripped_invalid_ids).
    """
    valid_map: dict[str, RetrievedChunk] = {c.citation_id: c for c in retrieved_chunks}
    invalid_found: list[str] = []
    used_order: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        cid = f"C{match.group(1)}"
        if cid in valid_map:
            if cid not in used_order:
                used_order.append(cid)
            return f"[{cid}]"
        if cid not in invalid_found:
            invalid_found.append(cid)
        return ""

    cleaned_text = _expand_grouped_citations(raw_text)
    cleaned_text = _CITATION_TAG_RE.sub(_replace, cleaned_text)
    cleaned_text = re.sub(r"\s{2,}", " ", cleaned_text).strip()

    for cid in extra_cited_ids or []:
        norm = cid.strip().lstrip("[").rstrip("]")
        if norm in valid_map and norm not in used_order:
            used_order.append(norm)

    # If the model omitted inline tags even though evidence chunks were used, include top chunks as retrieved references
    bound_citations: list[dict[str, Any]] = []
    target_ids = used_order if used_order else [c.citation_id for c in retrieved_chunks[:3]]
    for cid in target_ids:
        ch = valid_map[cid]
        bound_citations.append(
            {
                "citation_id": ch.citation_id,
                "chunk_id": ch.chunk_id,
                "document_id": ch.document_id,
                "filename": ch.filename,
                "document_title": ch.document_title or ch.filename,
                "page_number": ch.page_number,
                "sheet_name": ch.sheet_name,
                "section_heading": ch.section_heading,
                "location": format_location(ch),
                "excerpt": ch.excerpt,
                "full_text": ch.text,
                "vector_score": ch.vector_score,
                "bm25_score": ch.bm25_score,
                "hybrid_score": ch.hybrid_score,
                "rerank_score": ch.rerank_score,
                "inline_cited": cid in used_order,
            }
        )

    return cleaned_text, bound_citations, invalid_found


class EvidenceEngine:
    """Central RAG orchestrator for Research Chat, evidence assembly, and document summaries."""

    def __init__(
        self,
        db: DatabaseManager,
        retriever: HybridRetriever,
        llm: LLMService,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.llm = llm

    def build_evidence_context(self, chunks: list[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for ch in chunks:
            loc = format_location(ch)
            blocks.append(
                f"[{ch.citation_id}] Source: {ch.filename} ({loc})\n"
                f"Title: {ch.document_title or ch.filename} | Date: {ch.publication_date or 'Unknown'}\n"
                f"Excerpt:\n{ch.text}"
            )
        return "\n\n---\n\n".join(blocks)

    def _contextualize_followup(
        self, question: str, history: list[dict[str, Any]]
    ) -> str:
        if not history:
            return question
        recent = history[-4:]
        # Quick heuristic: if question is short or contains anaphora, rewrite using LLM (with fallback)
        lower_q = question.lower()
        needs_rewrite = len(question.split()) <= 10 or any(
            tok in lower_q
            for tok in (" it", " they", " them", " that", " those", " these", " this ", "compare", "same", "earlier", "above", "both")
        )
        if not needs_rewrite:
            return question

        hist_text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:400]}" for m in recent
        )
        if not self.llm.is_configured:
            prev_user = [m["content"] for m in recent if m["role"] == "user"]
            return f"{prev_user[-1]} {question}" if prev_user else question

        try:
            rewritten = self.llm.generate_text(
                prompt=(
                    f"Conversation history:\n{hist_text}\n\n"
                    f"Latest follow-up question: {question}\n\n"
                    "Rewrite the latest question into a standalone search query that resolves pronouns "
                    "and references from history. Return ONLY the rewritten query text."
                ),
                temperature=0.0,
                max_output_tokens=120,
            )
            cleaned = rewritten.strip().strip('"').strip("'")
            return cleaned if len(cleaned) >= 4 else question
        except Exception as exc:
            logger.warning("Follow-up contextualization failed, using fallback: %s", exc)
            prev_user = [m["content"] for m in recent if m["role"] == "user"]
            return f"{prev_user[-1]} {question}" if prev_user else question

    def answer_question(
        self,
        question: str,
        conversation_id: str | None = None,
        mode: str = "direct",
        document_ids: list[str] | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        norm_mode = mode if mode in _MODE_GUIDANCE else "direct"

        docs = self.db.list_documents(status="indexed")
        if not docs:
            return {
                "conversation_id": conversation_id,
                "mode": norm_mode,
                "answer_markdown": (
                    "No indexed documents are currently available in your library. "
                    "Please upload research documents or load the sample corpus first."
                ),
                "supported_by_documents": [],
                "reasonable_interpretations": [],
                "gaps_or_unestablished": ["No documents uploaded or indexed."],
                "citations": [],
                "retrieval_query": question,
                "telemetry": {
                    "retrieval_latency_ms": 0.0,
                    "total_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    "chunks_retrieved": 0,
                    "insufficient_evidence": True,
                },
            }

        history = (
            self.db.get_messages(conversation_id, limit=10)
            if conversation_id
            else []
        )
        retrieval_query = self._contextualize_followup(question, history)
        effective_top_k = top_k if norm_mode == "direct" else max(top_k, 8)
        retrieval: RetrievalResult = self.retriever.retrieve(
            query=retrieval_query,
            top_k=effective_top_k,
            document_ids=document_ids or None,
        )

        if not retrieval.chunks:
            conv = self.db.get_or_create_conversation(
                conversation_id=conversation_id, title=question[:60]
            )
            self.db.add_message(
                conversation_id=conv["conversation_id"],
                role="user",
                content=question,
                mode=norm_mode,
            )
            msg = (
                "Insufficient evidence: none of the uploaded documents matched your query "
                f"(`{retrieval_query}`). Try rephrasing or clearing document filters."
            )
            self.db.add_message(
                conversation_id=conv["conversation_id"],
                role="assistant",
                content=msg,
                mode=norm_mode,
                citations=[],
                metadata={"insufficient_evidence": True},
            )
            return {
                "conversation_id": conv["conversation_id"],
                "mode": norm_mode,
                "answer_markdown": msg,
                "supported_by_documents": [],
                "reasonable_interpretations": [],
                "gaps_or_unestablished": [
                    "No matching passages were retrieved from the selected documents."
                ],
                "citations": [],
                "retrieval_query": retrieval_query,
                "telemetry": {
                    "retrieval_latency_ms": retrieval.latency_ms,
                    "total_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    "chunks_retrieved": 0,
                    "insufficient_evidence": True,
                },
            }

        evidence_block = self.build_evidence_context(retrieval.chunks)
        recent_turns = "\n".join(
            f"{m['role'].upper()}: {m['content'][:350]}" for m in history[-4:]
        )

        system_instruction = (
            "You are Query Nest, a rigorous scientific and technical Evidence Intelligence engine. "
            "Your ONLY factual source is the provided retrieved document chunks [C1]..[Cn]. "
            "Strict rules:\n"
            "1. Never fabricate citations, page numbers, statistics, or quotations.\n"
            "2. Only cite using exact chunk tags like [C1], [C2] from the supplied evidence.\n"
            "3. Explicitly separate directly supported facts, reasonable interpretations, and what the documents do NOT establish.\n"
            "4. If evidence is insufficient to answer part or all of the question, state that plainly."
        )

        prompt = (
            f"{_MODE_GUIDANCE[norm_mode]}\n\n"
            f"Recent Conversation:\n{recent_turns or 'None'}\n\n"
            f"User Question: {question}\n"
            f"Standalone Retrieval Query: {retrieval_query}\n\n"
            f"Retrieved Evidence Chunks:\n{evidence_block}\n\n"
            "Respond strictly as JSON with this exact schema:\n"
            "{\n"
            '  "answer_markdown": "Well-structured markdown answer using inline [C1], [C2] citations.",\n'
            '  "supported_by_documents": ["Direct evidence point with [C1]"],\n'
            '  "reasonable_interpretations": ["Careful analytical interpretation clearly framed as inference"],\n'
            '  "gaps_or_unestablished": ["What cannot be verified or is missing from the uploaded documents"],\n'
            '  "cited_ids": ["C1", "C2"]\n'
            "}"
        )

        data = self.llm.generate_json(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.15,
            max_output_tokens=2800,
        )

        raw_answer = str(data.get("answer_markdown") or "").strip()
        if not raw_answer:
            raw_answer = "No structured answer could be synthesized from the retrieved evidence."

        sanitized_answer, bound_citations, invalid_ids = validate_and_bind_citations(
            raw_answer,
            retrieval.chunks,
            extra_cited_ids=[str(x) for x in (data.get("cited_ids") or [])],
        )

        def _clean_list(items: Any) -> list[str]:
            if not isinstance(items, list):
                return []
            out: list[str] = []
            for item in items:
                cleaned, _, _ = validate_and_bind_citations(str(item), retrieval.chunks)
                if cleaned:
                    out.append(cleaned)
            return out

        supported = _clean_list(data.get("supported_by_documents"))
        interpretations = _clean_list(data.get("reasonable_interpretations"))
        gaps = _clean_list(data.get("gaps_or_unestablished"))

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        telemetry = {
            "retrieval_latency_ms": retrieval.latency_ms,
            "total_latency_ms": total_ms,
            "vector_candidates": retrieval.vector_candidates,
            "bm25_candidates": retrieval.bm25_candidates,
            "fused_candidates": retrieval.fused_candidates,
            "chunks_retrieved": len(retrieval.chunks),
            "reranked": retrieval.reranked,
            "stripped_invalid_citations": invalid_ids,
            "insufficient_evidence": False,
        }

        conv = self.db.get_or_create_conversation(
            conversation_id=conversation_id, title=question[:60]
        )
        self.db.add_message(
            conversation_id=conv["conversation_id"],
            role="user",
            content=question,
            mode=norm_mode,
        )
        self.db.add_message(
            conversation_id=conv["conversation_id"],
            role="assistant",
            content=sanitized_answer,
            mode=norm_mode,
            citations=bound_citations,
            metadata={
                "supported_by_documents": supported,
                "reasonable_interpretations": interpretations,
                "gaps_or_unestablished": gaps,
                "retrieval_query": retrieval_query,
                "telemetry": telemetry,
            },
        )

        return {
            "conversation_id": conv["conversation_id"],
            "mode": norm_mode,
            "answer_markdown": sanitized_answer,
            "supported_by_documents": supported,
            "reasonable_interpretations": interpretations,
            "gaps_or_unestablished": gaps,
            "citations": bound_citations,
            "retrieval_query": retrieval_query,
            "telemetry": telemetry,
        }

    def summarize_documents(
        self, document_ids: list[str] | None = None
    ) -> dict[str, Any]:
        docs = self.db.list_documents(status="indexed")
        if document_ids:
            selected_set = set(document_ids)
            docs = [d for d in docs if d["document_id"] in selected_set]
        if not docs:
            raise ValueError("No indexed documents selected for summarization.")

        # Gather representative chunks across each selected document
        selected_chunks: list[RetrievedChunk] = []
        cid_counter = 1
        per_doc_limit = max(2, min(5, 16 // len(docs)))
        for doc in docs:
            doc_chunks = self.db.get_chunks(document_ids=[doc["document_id"]])
            if not doc_chunks:
                continue
            # Evenly sample across beginning, middle, and conclusion
            if len(doc_chunks) <= per_doc_limit:
                picked = doc_chunks
            else:
                step = (len(doc_chunks) - 1) / (per_doc_limit - 1)
                indices = sorted({round(i * step) for i in range(per_doc_limit)})
                picked = [doc_chunks[i] for i in indices]

            for row in picked:
                text = row["text"]
                selected_chunks.append(
                    RetrievedChunk(
                        chunk_id=row["chunk_id"],
                        document_id=row["document_id"],
                        filename=row["filename"],
                        file_type=row["file_type"],
                        document_title=row.get("document_title"),
                        author=row.get("author"),
                        publication_date=row.get("publication_date"),
                        page_number=row.get("page_number"),
                        sheet_name=row.get("sheet_name"),
                        section_heading=row.get("section_heading"),
                        text=text,
                        excerpt=text[:320].strip() + ("..." if len(text) > 320 else ""),
                        citation_id=f"C{cid_counter}",
                    )
                )
                cid_counter += 1

        evidence_block = self.build_evidence_context(selected_chunks)
        prompt = (
            "Generate a structured research summary across the selected documents.\n"
            "Include:\n"
            "1. Research Objectives & Scope\n"
            "2. Core Methodologies & Datasets\n"
            "3. Key Findings & Reported Metrics\n"
            "4. Explicitly Stated Limitations & Conclusions\n\n"
            "Cite every point using exact chunk tags [C1], [C2], etc. Do not invent claims outside the chunks.\n\n"
            f"Evidence Chunks:\n{evidence_block}\n\n"
            "Return JSON with schema:\n"
            '{"summary_markdown": "...", "cited_ids": ["C1", "C2"]}'
        )
        data = self.llm.generate_json(prompt=prompt, temperature=0.15, max_output_tokens=2800)
        raw_summary = str(data.get("summary_markdown") or "").strip()
        cleaned_summary, citations, _ = validate_and_bind_citations(
            raw_summary,
            selected_chunks,
            extra_cited_ids=[str(x) for x in (data.get("cited_ids") or [])],
        )
        return {
            "summary_markdown": cleaned_summary,
            "citations": citations,
            "documents_summarized": [d["filename"] for d in docs],
        }
