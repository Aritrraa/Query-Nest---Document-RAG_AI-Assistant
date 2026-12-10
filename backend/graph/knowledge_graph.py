"""Advanced evidence-grounded Knowledge Graph Builder with normalization, clusters, and cross-doc links."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from typing import Any

import networkx as nx

from backend.database import DatabaseManager
from backend.evidence import format_location, sample_corpus_chunks
from backend.services import LLMService

logger = logging.getLogger(__name__)

ENTITY_TYPES = {
    "Researcher",
    "Organization",
    "Algorithm",
    "Dataset",
    "Technology",
    "Method",
    "Concept",
    "Finding",
    "Metric",
}

_ENTITY_TYPE_PRIORITY = {
    "Algorithm": 9,
    "Dataset": 8,
    "Metric": 7,
    "Method": 6,
    "Technology": 5,
    "Researcher": 4,
    "Organization": 3,
    "Finding": 2,
    "Concept": 1,
}

RELATION_TYPES = {
    "USES",
    "INTRODUCES",
    "EVALUATES",
    "COMPARES_WITH",
    "IMPROVES",
    "DEPENDS_ON",
    "APPLIES_TO",
    "ASSOCIATED_WITH",
    "CONTRADICTS",
    "EXTENDS",
}

_RELATION_ALIASES = {
    "COMPARES": "COMPARES_WITH",
    "COMPARE": "COMPARES_WITH",
    "COMPARE_WITH": "COMPARES_WITH",
    "OUTPERFORMS": "IMPROVES",
    "USE": "USES",
    "UTILIZES": "USES",
    "CONFLICTS_WITH": "CONTRADICTS",
    "RELATED_TO": "ASSOCIATED_WITH",
}

# Canonical surface alias mapping for deterministic entity deduplication
_CANONICAL_ALIASES: dict[str, tuple[str, str | None]] = {
    "all minilm l6 v2": ("all-MiniLM-L6-v2", "Algorithm"),
    "sentence transformers all minilm l6 v2": ("all-MiniLM-L6-v2", "Algorithm"),
    "minilm l6 v2": ("all-MiniLM-L6-v2", "Algorithm"),
    "minilm": ("all-MiniLM-L6-v2", "Algorithm"),
    "ms marco minilm l 6 v2": ("ms-marco-MiniLM-L-6-v2", "Algorithm"),
    "cross encoder ms marco minilm l 6 v2": ("ms-marco-MiniLM-L-6-v2", "Algorithm"),
    "bm25": ("BM25", "Algorithm"),
    "bm25okapi": ("BM25", "Algorithm"),
    "bm25 lexical": ("BM25", "Algorithm"),
    "bm25 lexical only": ("BM25", "Algorithm"),
    "bm25 only": ("BM25", "Algorithm"),
    "hybrid rrf": ("Hybrid RRF", "Method"),
    "hybrid rrf dense bm25": ("Hybrid RRF", "Method"),
    "hybrid retrieval": ("Hybrid RRF", "Method"),
    "hybrid sparse dense retrieval": ("Hybrid RRF", "Method"),
    "reciprocal rank fusion": ("Hybrid RRF", "Method"),
    "rrf": ("Hybrid RRF", "Method"),
    "dense retrieval": ("Dense Vector Retrieval", "Method"),
    "dense vector retrieval": ("Dense Vector Retrieval", "Method"),
    "dense only retrieval": ("Dense Vector Retrieval", "Method"),
    "dense vector only": ("Dense Vector Retrieval", "Method"),
    "dense bi encoder": ("Dense Vector Retrieval", "Method"),
    "dense embeddings": ("Dense Vector Retrieval", "Method"),
    "cross encoder": ("Cross-Encoder Reranking", "Method"),
    "cross encoder reranking": ("Cross-Encoder Reranking", "Method"),
    "cross encoder reranker": ("Cross-Encoder Reranking", "Method"),
    "reranker": ("Cross-Encoder Reranking", "Method"),
    "chroma": ("ChromaDB", "Technology"),
    "chromadb": ("ChromaDB", "Technology"),
    "llamaindex": ("LlamaIndex", "Technology"),
    "llama index": ("LlamaIndex", "Technology"),
    "sentencesplitter": ("SentenceSplitter", "Technology"),
    "gemini flash": ("Gemini Flash", "Algorithm"),
    "gemini 1 5 flash": ("Gemini Flash", "Algorithm"),
    "gemini 2 5 flash": ("Gemini Flash", "Algorithm"),
    "gemini 3 5 flash lite": ("Gemini Flash", "Algorithm"),
    "recall 5": ("Recall@5", "Metric"),
    "recall at 5": ("Recall@5", "Metric"),
    "mrr 10": ("MRR@10", "Metric"),
    "mrr at 10": ("MRR@10", "Metric"),
    "factoid precision": ("Factoid Precision", "Metric"),
    "retrieval latency": ("Retrieval Latency", "Metric"),
    "cpu latency": ("Retrieval Latency", "Metric"),
    "ms marco": ("MS MARCO", "Dataset"),
    "scifact": ("SciFact", "Dataset"),
    "beir scifact": ("SciFact", "Dataset"),
    "bioasq": ("BioASQ", "Dataset"),
    "bioasq subset": ("BioASQ", "Dataset"),
    "hotpotqa": ("HotpotQA", "Dataset"),
}

_FALLBACK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Algorithm", re.compile(r"\b(Transformer|BERT|RoBERTa|GPT-?[234]?|LLaMA|BM25Okapi|BM25|TF-IDF|SVM|Random Forest|XGBoost|LSTM|CNN|KNN|Naive Bayes|ResNet|BART|T5|RAG|GraphRAG|sentence-transformers/all-MiniLM-L6-v2|all-MiniLM-L6-v2|cross-encoder/ms-marco-MiniLM-L-6-v2|ms-marco-MiniLM-L-6-v2|Gemini Flash)\b", re.I)),
    ("Dataset", re.compile(r"\b(SQuAD(?:\s*2\.0)?|GLUE|SuperGLUE|MMLU|MS[\s\-]MARCO|Natural Questions|HotpotQA|FEVER|BEIR-SciFact|SciFact|BioASQ(?:-subset)?|ImageNet|MNIST|CIFAR-10|WikiText|PubMedQA|BEIR)\b")),
    ("Metric", re.compile(r"\b(Recall@5|MRR@10|Precision@5|F1[\s\-]Score|Accuracy|Factoid Precision|Retrieval Latency|MRR)\b", re.I)),
    ("Method", re.compile(r"\b(fine-tuning|zero-shot|few-shot|dense vector retrieval|dense retrieval|hybrid sparse-dense retrieval|hybrid retrieval|hybrid RRF|reciprocal rank fusion|cross-encoder reranking|cross-encoder reranker|full-context stuffing|long-context stuffing|chunking|chain-of-thought|contrastive learning|cross-validation)\b", re.I)),
    ("Technology", re.compile(r"\b(PyTorch|TensorFlow|ChromaDB|LlamaIndex|SentenceSplitter|LangChain|FAISS|HuggingFace|PyPDF|Flask|SQLite|spaCy|NetworkX|openpyxl)\b")),
]

_VERB_RELATION_MAP = [
    (re.compile(r"\b(contradict|disagree|refute|conflict|inconsistent|contrary to)\b", re.I), "CONTRADICTS"),
    (re.compile(r"\b(outperform|improv|surpass|exceed|gain|boost|higher)\b", re.I), "IMPROVES"),
    (re.compile(r"\b(extend|build upon|expands)\b", re.I), "EXTENDS"),
    (re.compile(r"\b(compar|benchmark|versus|vs\.?)\b", re.I), "COMPARES_WITH"),
    (re.compile(r"\b(evaluat|measur|test|assess)\b", re.I), "EVALUATES"),
    (re.compile(r"\b(introduc|propos|present|novel)\b", re.I), "INTRODUCES"),
    (re.compile(r"\b(depend|requir|reli|built on)\b", re.I), "DEPENDS_ON"),
    (re.compile(r"\b(appli|applied to|for)\b", re.I), "APPLIES_TO"),
    (re.compile(r"\b(us|employ|utiliz|leverag|pair|combin|stor)\b", re.I), "USES"),
]


def _normalize_key(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", (raw or "").lower()).strip()
    cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned)
    return cleaned


def normalize_entity_name(name: str, entity_type: str = "Concept") -> tuple[str, str, str]:
    """
    Normalize entity surface strings deterministically.
    Returns (canonical_key, canonical_label, resolved_type).
    """
    clean_surface = " ".join(str(name or "").split()).strip()
    norm_key = _normalize_key(clean_surface)
    resolved_type = entity_type if entity_type in ENTITY_TYPES else "Concept"
    if entity_type == "Event":
        resolved_type = "Concept"

    if norm_key in _CANONICAL_ALIASES:
        canonical_label, alias_type = _CANONICAL_ALIASES[norm_key]
        canonical_key = _normalize_key(canonical_label)
        return canonical_key, canonical_label, alias_type or resolved_type

    return norm_key, clean_surface, resolved_type


def normalize_relation_type(raw_rel: str) -> str:
    rel = str(raw_rel or "ASSOCIATED_WITH").upper().strip().replace(" ", "_")
    rel = _RELATION_ALIASES.get(rel, rel)
    return rel if rel in RELATION_TYPES else "ASSOCIATED_WITH"


def _entity_mentioned_in_text(label: str, aliases: set[str], text: str) -> bool:
    hay = (text or "").lower()
    for candidate in [label, *aliases]:
        cand_low = candidate.lower().strip()
        if len(cand_low) >= 2 and cand_low in hay:
            return True
    # Fallback: check key tokens >= 3 chars for long multi-word entities/findings
    tokens = [t for t in re.findall(r"[a-z0-9]{3,}", label.lower())]
    if tokens and sum(1 for t in tokens if t in hay) >= max(1, len(tokens) // 2):
        return True
    return False


class KnowledgeGraphBuilder:
    """Builds an evidence-grounded NetworkX graph with clusters and cross-document connections."""

    def __init__(self, db: DatabaseManager, llm: LLMService) -> None:
        self.db = db
        self.llm = llm

    def _extract_with_nlp_fallback(
        self, chunks: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        entities: dict[str, dict[str, Any]] = {}
        relations: list[dict[str, Any]] = []

        for ch in chunks:
            # Extract header author/org metadata lines cleanly if present
            for line in ch["text"].splitlines()[:6]:
                if line.lower().startswith("authors:"):
                    for author in line.split(":", 1)[1].split(","):
                        a_name = author.strip()
                        if len(a_name) >= 3:
                            ckey, clabel, ctype = normalize_entity_name(a_name, "Researcher")
                            ent = entities.setdefault(
                                ckey,
                                {
                                    "name": clabel,
                                    "type": ctype,
                                    "description": f"Author referenced in {ch['filename']}.",
                                    "citation_ids": [],
                                    "aliases": [],
                                },
                            )
                            if ch["citation_id"] not in ent["citation_ids"]:
                                ent["citation_ids"].append(ch["citation_id"])
                elif line.lower().startswith("organization:"):
                    org = line.split(":", 1)[1].strip()
                    if len(org) >= 3:
                        ckey, clabel, ctype = normalize_entity_name(org, "Organization")
                        ent = entities.setdefault(
                            ckey,
                            {
                                "name": clabel,
                                "type": ctype,
                                "description": f"Research organization affiliated with {ch['filename']}.",
                                "citation_ids": [],
                                "aliases": [],
                            },
                        )
                        if ch["citation_id"] not in ent["citation_ids"]:
                            ent["citation_ids"].append(ch["citation_id"])

            sentences = re.split(r"(?<=[.!?])\s+|\n+", ch["text"])
            for sent in sentences:
                sent_clean = sent.strip()
                if len(sent_clean) < 12:
                    continue
                found_in_sent: list[tuple[str, str]] = []
                for etype, pat in _FALLBACK_PATTERNS:
                    for match in pat.finditer(sent_clean):
                        raw_name = match.group(0).strip()
                        ckey, clabel, ctype = normalize_entity_name(raw_name, etype)
                        ent = entities.setdefault(
                            ckey,
                            {
                                "name": clabel,
                                "type": ctype,
                                "description": sent_clean[:180],
                                "citation_ids": [],
                                "aliases": [],
                            },
                        )
                        if raw_name not in ent["aliases"] and raw_name != ent["name"]:
                            ent["aliases"].append(raw_name)
                        if ch["citation_id"] not in ent["citation_ids"]:
                            ent["citation_ids"].append(ch["citation_id"])
                        if clabel not in [x[0] for x in found_in_sent]:
                            found_in_sent.append((clabel, ctype))

                if len(found_in_sent) >= 2:
                    rel_type = "ASSOCIATED_WITH"
                    inferred = True
                    confidence = 0.58
                    for vpat, rname in _VERB_RELATION_MAP:
                        if vpat.search(sent_clean):
                            rel_type = rname
                            inferred = False
                            confidence = 0.82
                            break
                    src = found_in_sent[0][0]
                    for dst, _ in found_in_sent[1:3]:
                        if src.lower() != dst.lower():
                            relations.append(
                                {
                                    "source": src,
                                    "target": dst,
                                    "relation": rel_type,
                                    "citation_id": ch["citation_id"],
                                    "evidence_note": sent_clean[:220],
                                    "inferred": inferred,
                                    "confidence": confidence,
                                    "extraction_method": "nlp_rule_extraction",
                                }
                            )

        return list(entities.values()), relations

    def _extract_with_llm(
        self, chunks: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        evidence_text = "\n\n---\n\n".join(
            f"[{c['citation_id']}] {c['filename']} ({format_location(c)})\n{c['text']}"
            for c in chunks
        )
        prompt = (
            "Extract a factual, strictly source-grounded Knowledge Graph from these document chunks.\n"
            "Entity types allowed: Researcher, Organization, Algorithm, Dataset, Technology, Method, Concept, Finding, Metric.\n"
            "Relation types allowed: USES, INTRODUCES, EVALUATES, COMPARES_WITH, IMPROVES, DEPENDS_ON, APPLIES_TO, ASSOCIATED_WITH, CONTRADICTS, EXTENDS.\n"
            "Rules:\n"
            "- Normalize entity names consistently (e.g., use 'BM25', 'Hybrid RRF', 'Recall@5', 'MRR@10', 'ChromaDB').\n"
            "- Every entity MUST include a short 1-sentence description and ALL chunk tags [Cx] where it appears.\n"
            "- Every relationship MUST cite the exact chunk tag (e.g. 'C1') that supports it, provide a concise evidence_note, and a confidence score (0.50-0.98).\n"
            "- Set 'inferred': true ONLY if implied across sentences rather than explicitly stated.\n"
            "- Never invent entities or relationships not grounded in the chunks.\n\n"
            f"Chunks:\n{evidence_text}\n\n"
            "Return strict JSON:\n"
            "{\n"
            '  "entities": [{"name": "Entity Name", "type": "Algorithm", "description": "Short grounded description", "citation_ids": ["C1", "C4"]}],\n'
            '  "relationships": [\n'
            '    {"source": "Entity A", "target": "Entity B", "relation": "USES", "citation_id": "C1", "evidence_note": "Short grounded evidence", "inferred": false, "confidence": 0.9}\n'
            "  ]\n"
            "}"
        )
        raw = self.llm.generate_json(
            prompt=prompt,
            system_instruction="You extract normalized, verifiable scientific knowledge graphs strictly from supplied chunks.",
            temperature=0.1,
            max_output_tokens=4096,
        )
        entities = raw.get("entities") or []
        relations = raw.get("relationships") or []
        for rel in relations:
            if isinstance(rel, dict):
                rel.setdefault("extraction_method", "llm_extraction")
        return entities, relations

    def _detect_clusters(
        self,
        graph: nx.DiGraph,
        node_meta: dict[str, dict[str, Any]],
        edges_out: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if graph.number_of_nodes() == 0:
            return []

        undirected = graph.to_undirected()
        if undirected.number_of_edges() > 0:
            try:
                communities = list(nx.algorithms.community.greedy_modularity_communities(undirected))
            except Exception:
                communities = list(nx.connected_components(undirected))
        else:
            communities = [{nid} for nid in undirected.nodes()]

        # Sort clusters by size descending
        communities.sort(key=lambda c: len(c), reverse=True)
        clusters: list[dict[str, Any]] = []

        for idx, member_set in enumerate(communities, start=1):
            cluster_id = f"cluster_{idx}"
            member_nodes = [node_meta[nid] for nid in member_set if nid in node_meta]
            member_nodes.sort(
                key=lambda m: (graph.degree(m["id"]), len(m["citation_ids"])),
                reverse=True,
            )
            top_labels = [m["label"] for m in member_nodes[:2]]
            cluster_name = " & ".join(top_labels) if top_labels else f"Cluster {idx}"

            doc_map: dict[str, str] = {}
            for m in member_nodes:
                doc_map.update(m["documents"])
                m["cluster_id"] = cluster_id
                m["cluster_name"] = cluster_name

            cluster_edges = [
                e for e in edges_out if e["source"] in member_set and e["target"] in member_set
            ]
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_name": cluster_name,
                    "node_ids": [m["id"] for m in member_nodes],
                    "entity_count": len(member_nodes),
                    "edge_count": len(cluster_edges),
                    "main_topics": [m["label"] for m in member_nodes[:5]],
                    "important_entities": [
                        {
                            "id": m["id"],
                            "label": m["label"],
                            "type": m["type"],
                            "degree": int(graph.degree(m["id"])),
                        }
                        for m in member_nodes[:6]
                    ],
                    "related_documents": [
                        {"document_id": did, "filename": fname}
                        for did, fname in doc_map.items()
                    ],
                    "key_relationships": [
                        {
                            "source_label": e["source_label"],
                            "relation": e["relation"],
                            "target_label": e["target_label"],
                            "inferred": e["inferred"],
                        }
                        for e in cluster_edges[:6]
                    ],
                }
            )
        return clusters

    def _build_cross_document_entities(
        self,
        graph: nx.DiGraph,
        node_meta: dict[str, dict[str, Any]],
        edges_out: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        cross_docs: list[dict[str, Any]] = []
        for nid, meta in node_meta.items():
            if len(meta["documents"]) < 2:
                continue

            # Group supporting excerpts by document
            per_doc: dict[str, dict[str, Any]] = {}
            for ev in meta["evidence"]:
                did = ev["document_id"]
                if did not in per_doc:
                    per_doc[did] = {
                        "document_id": did,
                        "filename": ev["filename"],
                        "location": ev["location"],
                        "excerpt": ev["excerpt"],
                    }

            # Inspect connected methodologies, shared datasets, and conflicting relationships
            related_methods: list[str] = []
            shared_datasets: list[str] = []
            conflicting: list[dict[str, Any]] = []

            for nbr_id in set(graph.successors(nid)) | set(graph.predecessors(nid)):
                nbr = node_meta.get(nbr_id)
                if not nbr:
                    continue
                if nbr["type"] in {"Method", "Algorithm"} and nbr["label"] not in related_methods:
                    related_methods.append(nbr["label"])
                elif nbr["type"] == "Dataset" and nbr["label"] not in shared_datasets:
                    shared_datasets.append(nbr["label"])

            for e in edges_out:
                if (e["source"] == nid or e["target"] == nid) and e["relation"] == "CONTRADICTS":
                    conflicting.append(
                        {
                            "source_label": e["source_label"],
                            "target_label": e["target_label"],
                            "evidence_note": e["evidence_note"],
                            "source_document": e["source_document"],
                        }
                    )

            cross_docs.append(
                {
                    "entity_id": nid,
                    "canonical_name": meta["label"],
                    "type": meta["type"],
                    "document_count": len(meta["documents"]),
                    "mention_count": len(meta["citation_ids"]),
                    "documents": list(per_doc.values()),
                    "related_methodologies": related_methods,
                    "shared_datasets": shared_datasets,
                    "conflicting_relationships": conflicting,
                }
            )

        cross_docs.sort(key=lambda x: (x["document_count"], x["mention_count"]), reverse=True)
        return cross_docs

    def build_graph(
        self, document_ids: list[str] | None = None, force_refresh: bool = False
    ) -> dict[str, Any]:
        corpus_sig = self.db.get_corpus_signature()
        if not document_ids and not force_refresh:
            cached = self.db.get_cached_analysis("knowledge_graph", corpus_sig)
            if cached is not None:
                return {**cached, "cached": True}

        docs, chunks = sample_corpus_chunks(self.db, document_ids=document_ids, max_total=28)
        if not docs:
            return {
                "documents_analyzed": 0,
                "nodes": [],
                "edges": [],
                "clusters": [],
                "cross_document_entities": [],
                "stats": {
                    "node_count": 0,
                    "edge_count": 0,
                    "cluster_count": 0,
                    "cross_document_count": 0,
                    "direct_edges_count": 0,
                    "inferred_edges_count": 0,
                    "entity_types": {},
                },
                "extraction_mode": "empty",
                "cached": False,
            }

        chunk_by_cid = {c["citation_id"]: c for c in chunks}
        extraction_mode = "llm+networkx"
        try:
            if self.llm.is_configured:
                raw_entities, raw_relations = self._extract_with_llm(chunks)
            else:
                extraction_mode = "nlp_fallback+networkx"
                raw_entities, raw_relations = self._extract_with_nlp_fallback(chunks)
        except Exception as exc:
            logger.warning("LLM KG extraction failed, using NLP fallback: %s", exc)
            extraction_mode = "nlp_fallback+networkx"
            raw_entities, raw_relations = self._extract_with_nlp_fallback(chunks)

        graph = nx.DiGraph()
        node_index: dict[str, str] = {}  # canonical_key -> entity_id
        node_meta: dict[str, dict[str, Any]] = {}

        def _ensure_node(
            name: str,
            etype: str,
            cids: list[str],
            description: str = "",
            aliases: list[str] | None = None,
            validate_text: bool = True,
        ) -> str | None:
            raw_clean = " ".join(str(name or "").split()).strip()
            if not raw_clean or len(raw_clean) < 2:
                return None

            canonical_key, canonical_label, resolved_type = normalize_entity_name(raw_clean, etype)
            if not canonical_key:
                return None

            alias_set = {raw_clean, canonical_label, *(aliases or [])}
            valid_cids: list[str] = []
            for raw_cid in cids:
                cid = str(raw_cid).strip().lstrip("[").rstrip("]")
                ch = chunk_by_cid.get(cid)
                if not ch:
                    continue
                if validate_text and not _entity_mentioned_in_text(canonical_label, alias_set, ch["text"]):
                    # Check if entity actually appears in another chunk from the same corpus
                    continue
                valid_cids.append(cid)

            if not valid_cids and validate_text:
                # Try to locate actual chunks mentioning this entity if LLM misnumbered the tag
                for cid, ch in chunk_by_cid.items():
                    if _entity_mentioned_in_text(canonical_label, alias_set, ch["text"]):
                        valid_cids.append(cid)
                        if len(valid_cids) >= 3:
                            break

            if not valid_cids:
                return None

            if canonical_key not in node_index:
                eid = "ent_" + hashlib.sha1(canonical_key.encode("utf-8")).hexdigest()[:10]
                node_index[canonical_key] = eid
                node_meta[eid] = {
                    "id": eid,
                    "label": canonical_label,
                    "canonical_name": canonical_label,
                    "type": resolved_type,
                    "description": description.strip(),
                    "aliases": set(),
                    "citation_ids": [],
                    "chunk_ids": [],
                    "documents": {},
                    "document_titles": {},
                    "evidence": [],
                    "cluster_id": None,
                    "cluster_name": None,
                }
                graph.add_node(eid, label=canonical_label, type=resolved_type)
            else:
                eid = node_index[canonical_key]
                existing = node_meta[eid]
                # Upgrade generic type to specific type if discovered
                if _ENTITY_TYPE_PRIORITY.get(resolved_type, 0) > _ENTITY_TYPE_PRIORITY.get(existing["type"], 0):
                    existing["type"] = resolved_type
                    graph.nodes[eid]["type"] = resolved_type
                if not existing["description"] and description.strip():
                    existing["description"] = description.strip()

            entry = node_meta[eid]
            for a in alias_set:
                if a and a != entry["label"]:
                    entry["aliases"].add(a)

            for cid in valid_cids:
                if cid not in entry["citation_ids"]:
                    entry["citation_ids"].append(cid)
                    ch = chunk_by_cid[cid]
                    if ch["chunk_id"] not in entry["chunk_ids"]:
                        entry["chunk_ids"].append(ch["chunk_id"])
                    entry["documents"][ch["document_id"]] = ch["filename"]
                    entry["document_titles"][ch["document_id"]] = ch.get("document_title") or ch["filename"]
                    entry["evidence"].append(
                        {
                            "citation_id": cid,
                            "chunk_id": ch["chunk_id"],
                            "document_id": ch["document_id"],
                            "filename": ch["filename"],
                            "document_title": ch.get("document_title") or ch["filename"],
                            "location": format_location(ch),
                            "excerpt": ch["text"][:280] + ("..." if len(ch["text"]) > 280 else ""),
                            "full_text": ch["text"],
                        }
                    )
            return eid

        for ent in raw_entities:
            if not isinstance(ent, dict):
                continue
            _ensure_node(
                name=str(ent.get("name") or ""),
                etype=str(ent.get("type") or "Concept"),
                cids=[str(x) for x in (ent.get("citation_ids") or [])],
                description=str(ent.get("description") or ""),
                aliases=[str(x) for x in (ent.get("aliases") or [])],
                validate_text=True,
            )

        # Also enrich cross-document mentions across all chunks deterministically
        for eid, meta in list(node_meta.items()):
            aliases = meta["aliases"]
            for cid, ch in chunk_by_cid.items():
                if cid not in meta["citation_ids"] and _entity_mentioned_in_text(meta["label"], aliases, ch["text"]):
                    meta["citation_ids"].append(cid)
                    if ch["chunk_id"] not in meta["chunk_ids"]:
                        meta["chunk_ids"].append(ch["chunk_id"])
                    meta["documents"][ch["document_id"]] = ch["filename"]
                    meta["document_titles"][ch["document_id"]] = ch.get("document_title") or ch["filename"]
                    meta["evidence"].append(
                        {
                            "citation_id": cid,
                            "chunk_id": ch["chunk_id"],
                            "document_id": ch["document_id"],
                            "filename": ch["filename"],
                            "document_title": ch.get("document_title") or ch["filename"],
                            "location": format_location(ch),
                            "excerpt": ch["text"][:280] + ("..." if len(ch["text"]) > 280 else ""),
                            "full_text": ch["text"],
                        }
                    )

        edges_out: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        direct_count = 0
        inferred_count = 0

        for rel in raw_relations:
            if not isinstance(rel, dict):
                continue
            cid = str(rel.get("citation_id") or "").strip().lstrip("[").rstrip("]")
            ch = chunk_by_cid.get(cid)
            if not ch:
                continue

            src_id = _ensure_node(str(rel.get("source") or ""), "Concept", [cid], validate_text=True)
            dst_id = _ensure_node(str(rel.get("target") or ""), "Concept", [cid], validate_text=True)
            if not src_id or not dst_id or src_id == dst_id:
                continue

            # Validate that at least one endpoint appears directly in the relationship's cited chunk
            src_meta = node_meta[src_id]
            dst_meta = node_meta[dst_id]
            if not (
                _entity_mentioned_in_text(src_meta["label"], src_meta["aliases"], ch["text"])
                and _entity_mentioned_in_text(dst_meta["label"], dst_meta["aliases"], ch["text"])
            ):
                continue

            rel_type = normalize_relation_type(str(rel.get("relation") or "ASSOCIATED_WITH"))
            edge_key = (src_id, dst_id, rel_type)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)

            inferred = bool(rel.get("inferred", False))
            if inferred:
                inferred_count += 1
            else:
                direct_count += 1

            raw_conf = rel.get("confidence")
            try:
                confidence = round(min(0.99, max(0.35, float(raw_conf))), 2)
            except (TypeError, ValueError):
                confidence = 0.62 if inferred else 0.86

            method = str(rel.get("extraction_method") or ("nlp_rule_extraction" if extraction_mode.startswith("nlp") else "llm_extraction"))
            location = format_location(ch)
            excerpt = ch["text"][:280] + ("..." if len(ch["text"]) > 280 else "")

            graph.add_edge(src_id, dst_id, relation=rel_type, inferred=inferred, confidence=confidence)
            edges_out.append(
                {
                    "id": f"edge_{len(edges_out) + 1}",
                    "source": src_id,
                    "target": dst_id,
                    "source_label": src_meta["label"],
                    "target_label": dst_meta["label"],
                    "relation": rel_type,
                    "inferred": inferred,
                    "confidence": confidence,
                    "extraction_method": method,
                    "evidence_note": str(rel.get("evidence_note") or "").strip(),
                    "supporting_evidence": str(rel.get("evidence_note") or excerpt).strip(),
                    "source_document": ch["filename"],
                    "source_document_id": ch["document_id"],
                    "page_or_section": location,
                    "citation": {
                        "citation_id": cid,
                        "chunk_id": ch["chunk_id"],
                        "document_id": ch["document_id"],
                        "filename": ch["filename"],
                        "document_title": ch.get("document_title") or ch["filename"],
                        "location": location,
                        "excerpt": excerpt,
                        "full_text": ch["text"],
                    },
                }
            )

        clusters = self._detect_clusters(graph, node_meta, edges_out)
        cross_doc_entities = self._build_cross_document_entities(graph, node_meta, edges_out)

        type_counts: dict[str, int] = defaultdict(int)
        nodes_out: list[dict[str, Any]] = []
        for eid, meta in node_meta.items():
            deg = int(graph.degree(eid))
            type_counts[meta["type"]] += 1
            desc = meta["description"] or (
                f"{meta['type']} grounded in {', '.join(meta['documents'].values())}."
            )
            nodes_out.append(
                {
                    "id": eid,
                    "entity_id": eid,
                    "label": meta["label"],
                    "canonical_name": meta["canonical_name"],
                    "aliases": sorted(meta["aliases"]),
                    "type": meta["type"],
                    "description": desc,
                    "degree": deg,
                    "mention_count": len(meta["citation_ids"]),
                    "source_document_ids": list(meta["documents"].keys()),
                    "supporting_chunk_ids": meta["chunk_ids"],
                    "cross_document": len(meta["documents"]) >= 2,
                    "cluster_id": meta["cluster_id"],
                    "cluster_name": meta["cluster_name"],
                    "documents": [
                        {
                            "document_id": did,
                            "filename": fname,
                            "document_title": meta["document_titles"].get(did, fname),
                        }
                        for did, fname in meta["documents"].items()
                    ],
                    "evidence": meta["evidence"],
                }
            )

        result = {
            "documents_analyzed": len(docs),
            "nodes": nodes_out,
            "edges": edges_out,
            "clusters": clusters,
            "cross_document_entities": cross_doc_entities,
            "stats": {
                "node_count": len(nodes_out),
                "edge_count": len(edges_out),
                "cluster_count": len(clusters),
                "cross_document_count": len(cross_doc_entities),
                "direct_edges_count": direct_count,
                "inferred_edges_count": inferred_count,
                "entity_types": dict(type_counts),
                "connected_components": nx.number_weakly_connected_components(graph)
                if len(nodes_out) > 0
                else 0,
            },
            "extraction_mode": extraction_mode,
            "cached": False,
        }
        if not document_ids:
            self.db.save_analysis("knowledge_graph", corpus_sig, result)
        return result
