# Query Nest — AI-Powered Evidence Intelligence & Research Platform

> **From scattered documents to connected, verifiable knowledge.**

Query Nest is a local-first, full-stack **Evidence Intelligence & Research Investigation Platform** built with **Flask**, **LlamaIndex**, **ChromaDB**, **BM25**, **SQLite**, **NetworkX + Cytoscape.js**, and **Google Gemini (`google-genai`)**. Rather than acting as a generic single-PDF chatbot, Query Nest turns multi-document research collections into a verifiable investigation workspace with traceable citations, closed-corpus claim verification, cross-document contradiction analysis, knowledge graph exploration, and research intelligence.

---

## Core Capabilities

### 1. Research Chat (Multi-Turn & Mode-Aware)
- **Three Response Modes**:
  - **Direct Answer**: Concise answers anchored to retrieved source chunks.
  - **Deep Research**: Thorough multi-document synthesis comparing methodologies, metrics, and nuances.
  - **Critical Review**: Analyzes assumptions, experimental constraints, and evidence strength.
- **Epistemic Transparency**: Every response separates:
  - *Supported by Documents*
  - *Reasonable Interpretations*
  - *Not Established / Gaps*
- **Traceable Citations**: Inline `[C1]`, `[C2]` citation chips map deterministically to exact SQLite chunk IDs, source filenames, page/sheet locations, and retrieval scores in the **Evidence Inspector** panel. Invalid/fabricated citation markers are automatically stripped.
- **Conversation Memory**: Follow-up queries are contextualized against recent conversation turns before hybrid retrieval runs.

### 2. Claim Verification Engine (Closed-Corpus)
- Evaluates user claims strictly against uploaded documents using dual-angle retrieval (supporting + counter-evidence/caveat queries).
- Classifies verdicts into `SUPPORTED`, `PARTIALLY SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT EVIDENCE` with confidence explanations and clickable supporting/contradicting passages.

### 3. Contradiction Lab
- Scans across multiple documents to surface diverging claims, conflicting metrics, or differing methodological conclusions.
- Distinguishes **Genuine Conflicts** from **Contextual / Methodological Differences** and **Potential Contradictions** caused by different datasets or experimental setups.

### 4. Knowledge Graph Explorer
- Extracts typed entities (`Algorithm`, `Method`, `Dataset`, `Technology`, `Concept`, `Researcher`, `Organization`, `Finding`, `Event`) and directed relationships (`USES`, `INTRODUCES`, `EVALUATES`, `COMPARES_WITH`, `IMPROVES`, `DEPENDS_ON`, `APPLIES_TO`, `ASSOCIATED_WITH`, `CONTRADICTS`, `EXTENDS`) grounded in source chunks.
- Constructs a **NetworkX** directed graph with automatic community cluster discovery and cross-document shared-entity tracking, rendered in an interactive **Cytoscape.js** explorer with entity-type filtering, cluster inspection, neighborhood expansion, direct vs. inferred edge styling, and click-to-inspect evidence. Includes an automatic deterministic NLP fallback if the LLM is unavailable.

### 5. Research Intelligence
- **Research Gap Explorer**: Surfaces repeated limitations, high-attention topics, frequent methods, limited coverage areas, underexplored combinations, and grounded future questions (explicitly scoped to the uploaded collection).
- **Methodology Comparison**: Structured comparison matrix across documents (Objective, Methodology, Models/Algorithms, Dataset, Metrics, Findings, Limitations).
- **Research Timeline**: Chronological ordering using extracted metadata/text dates only—missing dates are marked `Undated` and never invented.

### 6. Document Processing & Library
- Supports **PDF** (page-level provenance + scanned-PDF detection), **DOCX** (heading-aware sections + tables), **XLSX/XLS** (all sheets preserved with `sheet_name` metadata), and **TXT**.
- SHA-256 duplicate detection, persistent **SQLite** metadata/chunks/history, and persistent **ChromaDB** vector storage.
- Deleting any document cleans up its physical upload, SQLite chunks/metadata, ChromaDB vectors, and cached corpus analyses.

---

## Architecture Overview

```text
Document Upload (PDF / DOCX / XLSX / XLS / TXT)
  └─▶ Validation & SHA-256 Duplicate Check
        └─▶ Page / Sheet / Section Extraction + Metadata Enrichment
              └─▶ SentenceSplitter Chunking (LlamaIndex)
                    ├─▶ SQLite Persistence (documents, chunks, conversations, verifications, analyses)
                    └─▶ ChromaDB Vector Indexing (all-MiniLM-L6-v2 or Gemini embeddings)
                          │
User Query / Claim ───────┴─▶ Hybrid Retriever (Chroma Cosine + BM25Okapi + RRF Fusion)
                                └─▶ Deduplication & Local Cross-Encoder Reranking
                                      └─▶ Grounded Synthesis (Google GenAI Gemini 3.5 Flash Lite)
                                            └─▶ Strict Citation Validation & Evidence Inspector
```

---

## Project Structure

```text
query-nest/
├── app.py                     # Flask application factory & entrypoint
├── config.py                  # Environment, storage paths, and retrieval settings
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── pytest.ini                 # Pytest configuration
├── backend/
│   ├── analysis/              # ClaimVerifier, ContradictionLab, ResearchIntelligenceService
│   ├── database/              # SQLite DatabaseManager & schema
│   ├── evidence/              # EvidenceEngine & citation validator
│   ├── graph/                 # KnowledgeGraphBuilder (LLM + NLP fallback + NetworkX)
│   ├── ingestion/             # Multi-format extractors & metadata-preserving chunker
│   ├── retrieval/             # HybridRetriever (ChromaDB + BM25 + RRF + CrossEncoder)
│   ├── routes/                # Flask web & REST API blueprints (/api/*)
│   └── services/              # Google GenAI LLMService, EmbeddingService, IngestionService
├── frontend/
│   ├── templates/
│   │   ├── landing.html       # Editorial landing page (/)
│   │   └── index.html         # Multi-module research workspace (/workspace)
│   └── static/
│       ├── css/               # tokens.css, landing.css, styles.css (dark/light themes)
│       └── js/app.js          # Safe DOMPurify + Marked + Cytoscape workspace controller
├── sample_corpus/             # 4 curated sample research files (3 papers + multi-sheet XLSX)
├── tests/                     # Automated pytest suite
├── evaluation/                # Benchmark dataset & real execution evaluation runner
└── storage/                   # Local runtime uploads, ChromaDB, and SQLite DB (gitignored)
```

---

## Setup & Installation

### Prerequisites
- Python **3.10+** (verified on Python 3.12.7)
- A Google **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/)

### 1. Create & Activate Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env.local` and set your key:
```bash
# Windows:
copy .env.example .env.local
# macOS/Linux:
cp .env.example .env.local
```
Then edit `.env.local`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-001
EMBEDDING_PROVIDER=local
USE_RERANKER=true
PORT=5000
MAX_UPLOAD_MB=100
FLASK_SECRET_KEY=replace-with-a-long-random-string
```
- `EMBEDDING_PROVIDER=local` uses `sentence-transformers/all-MiniLM-L6-v2` locally for fast, zero-rate-limit indexing; set `EMBEDDING_PROVIDER=gemini` to use `gemini-embedding-001`.
- `USE_RERANKER=true` enables `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking with automatic RRF fallback if unavailable.
- Preferences updated in workspace **Settings** (`llm_model`, `use_reranker`, `default_chat_mode`, researcher profile) persist in SQLite `workspace_settings` and override environment defaults at startup.

### 4. Run the Application
```bash
python app.py
```
1. Open `http://127.0.0.1:5000/` for the **Editorial Landing Page**.
2. Click **Open Research Workspace** (or visit `http://127.0.0.1:5000/workspace`) to launch the workspace.
3. Click **Load Sample Corpus** in the left sidebar (`Corpus Scope`) or inside **Document Library** to index the pre-built 4-document research collection immediately, or drag and drop your own PDF/DOCX/XLSX/XLS/TXT files.
4. Explore **Overview**, **Research Chat**, **Claim Verification**, **Contradiction Lab**, **Knowledge Graph**, **Research Intelligence**, **Methodology Comparison**, **Research Timeline**, and **Settings**.

---

## Testing & Evaluation

### Run Automated Tests
```bash
python -m pytest -v
```

### Run Retrieval & End-to-End Evaluation Benchmark
```bash
python evaluation/run_eval.py
```
Results are saved to `evaluation/evaluation_results.json` and displayed inside **Overview** and **Document Library → Retrieval & Evaluation Metrics**.

---

## Known Limitations
- **Scanned PDFs**: PDFs containing only scanned images without an embedded text layer cannot be extracted and are explicitly flagged on upload rather than silently indexed.
- **Closed-Corpus Scope**: Claim verification, contradiction detection, and research gaps evaluate only the uploaded collection—never external web facts or field-wide novelty.
- **API Dependency for Reasoning**: Local vector + BM25 + CrossEncoder retrieval works offline, while LLM synthesis requires a valid `GEMINI_API_KEY` (and degrades gracefully with clear error messages if missing or rate-limited).
- **Corpus Size**: Contradiction Lab, Knowledge Graph, and Intelligence modules sample representative chunks per document to stay within prompt token budgets on large multi-paper uploads.
