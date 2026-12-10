"""Persistent ChromaDB + BM25 hybrid retrieval with RRF fusion, deduplication, and reranking."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from backend.database import DatabaseManager
from backend.services import EmbeddingService

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\b[a-zA-Z0-9][a-zA-Z0-9_\-\.]*\b")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return inter / union if union else 0.0


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    document_title: str | None
    author: str | None
    publication_date: str | None
    page_number: int | None
    sheet_name: str | None
    section_heading: str | None
    text: str
    excerpt: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: float | None = None
    citation_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    latency_ms: float
    vector_candidates: int
    bm25_candidates: int
    fused_candidates: int
    reranked: bool


class HybridRetriever:
    """Combines persistent ChromaDB dense retrieval with SQLite-backed BM25 sparse retrieval."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: EmbeddingService,
        chroma_dir: Path | str,
        collection_name: str = "query_nest_evidence",
        use_reranker: bool = True,
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.use_reranker = use_reranker
        self.reranker_model_name = reranker_model_name

        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._bm25: BM25Okapi | None = None
        self._bm25_chunk_ids: list[str] = []
        self._bm25_doc_ids: list[str] = []
        self._bm25_dirty = True
        self._reranker: Any = None
        self._reranker_failed = False

    def mark_bm25_dirty(self) -> None:
        self._bm25_dirty = True

    def _ensure_bm25(self) -> None:
        if not self._bm25_dirty and self._bm25 is not None:
            return
        chunks = self.db.get_chunks()
        if not chunks:
            self._bm25 = None
            self._bm25_chunk_ids = []
            self._bm25_doc_ids = []
            self._bm25_dirty = False
            return

        corpus_tokens: list[list[str]] = []
        self._bm25_chunk_ids = []
        self._bm25_doc_ids = []
        for ch in chunks:
            header_context = " ".join(
                filter(
                    None,
                    [
                        ch.get("document_title"),
                        ch.get("filename"),
                        ch.get("section_heading"),
                        ch.get("sheet_name"),
                    ],
                )
            )
            tokens = tokenize(f"{header_context} {ch['text']}")
            corpus_tokens.append(tokens if tokens else ["empty"])
            self._bm25_chunk_ids.append(ch["chunk_id"])
            self._bm25_doc_ids.append(ch["document_id"])

        self._bm25 = BM25Okapi(corpus_tokens)
        self._bm25_dirty = False

    def _get_reranker(self) -> Any:
        if not self.use_reranker or self._reranker_failed:
            return None
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder

                try:
                    self._reranker = CrossEncoder(
                        self.reranker_model_name, local_files_only=True
                    )
                except Exception:
                    self._reranker = CrossEncoder(self.reranker_model_name)
            except Exception as exc:
                logger.warning("CrossEncoder reranker unavailable, falling back to RRF: %s", exc)
                self._reranker_failed = True
                return None
        return self._reranker

    def index_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [
            {
                "document_id": c["document_id"],
                "filename": c["filename"],
                "file_type": c["file_type"],
                "page_number": int(c["page_number"]) if c.get("page_number") is not None else -1,
                "sheet_name": c.get("sheet_name") or "",
                "section_heading": (c.get("section_heading") or "")[:200],
                "document_title": (c.get("document_title") or "")[:200],
                "chunk_index": int(c["chunk_index"]),
            }
            for c in chunks
        ]
        # Upsert in batches to stay well below SQLite/Chroma batch limits
        for start in range(0, len(ids), 100):
            end = start + 100
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )
        self.mark_bm25_dirty()

    def delete_document(self, document_id: str) -> None:
        try:
            self._collection.delete(where={"document_id": document_id})
        except Exception as exc:
            logger.warning("Chroma delete warning for %s: %s", document_id, exc)
        self.mark_bm25_dirty()

    def clear_all(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.mark_bm25_dirty()

    def count_vectors(self) -> int:
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def _vector_search(
        self, query: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[str, float]]:
        total = self.count_vectors()
        if total == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if document_ids:
            if len(document_ids) == 1:
                where_filter = {"document_id": document_ids[0]}
            else:
                where_filter = {"document_id": {"$in": document_ids}}

        n_results = min(max(top_k, 1), total)
        query_emb = self.embedder.embed_query(query)
        try:
            res = self._collection.query(
                query_embeddings=[query_emb],
                n_results=n_results,
                where=where_filter,
            )
        except Exception as exc:
            logger.warning("Chroma query failed (possibly filtered subset empty): %s", exc)
            return []

        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        hits: list[tuple[str, float]] = []
        for cid, dist in zip(ids, distances):
            sim = max(0.0, 1.0 - float(dist))
            hits.append((cid, sim))
        return hits

    def _bm25_search(
        self, query: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[str, float]]:
        self._ensure_bm25()
        if not self._bm25 or not self._bm25_chunk_ids:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        allowed_docs = set(document_ids) if document_ids else None
        scored: list[tuple[str, float]] = []
        for cid, doc_id, score in zip(self._bm25_chunk_ids, self._bm25_doc_ids, scores):
            if allowed_docs is not None and doc_id not in allowed_docs:
                continue
            if score > 0:
                scored.append((cid, float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        top_k_vector: int = 12,
        top_k_bm25: int = 12,
        document_ids: list[str] | None = None,
        use_reranker: bool | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        vector_hits = self._vector_search(query, top_k=top_k_vector, document_ids=document_ids)
        bm25_hits = self._bm25_search(query, top_k=top_k_bm25, document_ids=document_ids)

        rrf_k = 60.0
        rrf_scores: dict[str, float] = {}
        vec_score_map: dict[str, float] = {}
        bm25_score_map: dict[str, float] = {}

        for rank, (cid, score) in enumerate(vector_hits, start=1):
            vec_score_map[cid] = score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (cid, score) in enumerate(bm25_hits, start=1):
            bm25_score_map[cid] = score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ordered_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        if not ordered_ids:
            elapsed = (time.perf_counter() - started) * 1000.0
            return RetrievalResult(
                chunks=[],
                latency_ms=round(elapsed, 2),
                vector_candidates=len(vector_hits),
                bm25_candidates=len(bm25_hits),
                fused_candidates=0,
                reranked=False,
            )

        # Hydrate chunk metadata from SQLite
        candidate_pool_ids = ordered_ids[: max(top_k * 3, 15)]
        chunk_rows = self.db.get_chunks_by_ids(candidate_pool_ids)

        # Deduplicate near-identical chunks while keeping ranked order
        deduped_rows: list[dict[str, Any]] = []
        seen_token_sets: list[set[str]] = []
        for cid in candidate_pool_ids:
            row = chunk_rows.get(cid)
            if not row:
                continue
            toks = set(tokenize(row["text"]))
            if any(_jaccard_similarity(toks, prev) >= 0.85 for prev in seen_token_sets):
                continue
            seen_token_sets.append(toks)
            deduped_rows.append(row)

        # Optional CrossEncoder reranking
        reranked = False
        rerank_map: dict[str, float] = {}
        should_rerank = self.use_reranker if use_reranker is None else use_reranker
        if should_rerank and len(deduped_rows) > 1:
            reranker = self._get_reranker()
            if reranker is not None:
                try:
                    pairs = [(query, r["text"][:1500]) for r in deduped_rows[:12]]
                    scores = reranker.predict(pairs, show_progress_bar=False)
                    for row, sc in zip(deduped_rows[:12], scores):
                        rerank_map[row["chunk_id"]] = float(sc)
                    deduped_rows[:12] = sorted(
                        deduped_rows[:12],
                        key=lambda r: rerank_map[r["chunk_id"]],
                        reverse=True,
                    )
                    reranked = True
                except Exception as exc:
                    logger.warning("Reranker prediction failed, keeping RRF order: %s", exc)

        selected = deduped_rows[:top_k]
        results: list[RetrievedChunk] = []
        for idx, row in enumerate(selected, start=1):
            text = row["text"]
            excerpt = text[:320].strip() + ("..." if len(text) > 320 else "")
            results.append(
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
                    excerpt=excerpt,
                    vector_score=round(vec_score_map.get(row["chunk_id"], 0.0), 4),
                    bm25_score=round(bm25_score_map.get(row["chunk_id"], 0.0), 4),
                    hybrid_score=round(rrf_scores.get(row["chunk_id"], 0.0), 5),
                    rerank_score=(
                        round(rerank_map[row["chunk_id"]], 4)
                        if row["chunk_id"] in rerank_map
                        else None
                    ),
                    citation_id=f"C{idx}",
                )
            )

        elapsed = (time.perf_counter() - started) * 1000.0
        return RetrievalResult(
            chunks=results,
            latency_ms=round(elapsed, 2),
            vector_candidates=len(vector_hits),
            bm25_candidates=len(bm25_hits),
            fused_candidates=len(ordered_ids),
            reranked=reranked,
        )
