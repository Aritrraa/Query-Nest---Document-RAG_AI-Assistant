# Query Nest — UI/UX Redesign Summary

## Overview
Redesigned the entire Query Nest frontend (Landing Page + 10-view Research Workspace + Evidence Inspector) into a dark editorial research-intelligence experience inspired by high-contrast monograph typography and calm analytical tooling, while preserving 100% of the Flask, SQLite, ChromaDB, Hybrid RAG, and Gemini backend capabilities.

## Files Created & Modified

### Created
- `frontend/static/css/tokens.css` — Core dark editorial palette (`#090909` / `#111214` / `#191a1d`, `#f4f2ee` warm ink, restrained `#a78bfa` violet accent, semantic sage/ochre/rose statuses), optional Light Paper reader override, and typography variables (`Instrument Serif`, `Fraunces`, `Inter`, `JetBrains Mono`).
- `frontend/static/css/landing.css` — Asymmetric editorial hero layout, hairline comparison tables, workspace anatomy preview, capabilities ledger, and pipeline monograph sections.
- `frontend/templates/landing.html` — Editorial landing page served at `/` featuring live index/evaluation telemetry and direct entry into `/workspace`.
- `docs/ui-redesign/DESIGN_SYSTEM.md` — Complete design-system specification.
- `docs/ui-redesign/REDESIGN_SUMMARY.md` — Redesign inventory and screenshot catalog.
- `docs/ui-redesign/qa_screenshots.py` — Automated Playwright visual QA & screenshot capture script.

### Modified
- `frontend/templates/index.html` — Rebuilt application shell at `/workspace` with grouped sidebar (`Main`, `Analysis`, `Intelligence`, `System`), Overview Dashboard, Document Library search/type filters, Settings panel, collapsible sidebar, breadcrumbs, and Evidence Inspector drawer.
- `frontend/static/css/styles.css` — Refactored modular workspace stylesheet using shared `tokens.css` variables, responsive breakpoints (`1200px`, `860px`), and zero horizontal overflow on mobile.
- `frontend/static/js/app.js` — Added hash-based routing (`#overview`, `#chat`, `#library`, `#verify`, `#contradictions`, `#graph`, `#intelligence`, `#methodologies`, `#timeline`, `#settings`), Overview dashboard rendering, Document Library filtering, Settings API integration, mobile drawer/inspector auto-collapse, and improved Cytoscape label legibility.
- `backend/database/db.py`, `backend/routes/api.py`, `app.py` — Added `workspace_settings` persistence (`GET/POST /api/settings` with masked API key reporting) and `/workspace` route while preserving `/` at HTTP 200.
- `tests/test_audit_edge_cases.py` — Added `test_workspace_route_and_masked_settings_api` and updated `test_xss_sanitization_present_in_frontend`.

## Screenshot Locations (`docs/ui-redesign/`)

### Before Screenshots (`docs/ui-redesign/before/`)
- `01_before_chat.png`
- `02_before_verify.png`
- `02_before_contradictions.png`
- `02_before_graph.png`
- `02_before_intelligence.png`
- `02_before_library.png`

### After Screenshots (`docs/ui-redesign/after/`)
- `01_landing_desktop.png` & `01_landing_full.png`
- `02_overview_desktop.png`
- `03_document_library.png`
- `04_research_chat_and_inspector.png`
- `05_claim_verification.png`
- `06_contradiction_lab.png`
- `07_knowledge_graph.png`
- `08_research_intelligence_gaps.png`
- `09_methodology_comparison.png`
- `10_research_timeline.png`
- `11_settings.png`
- `12_landing_mobile.png`
- `13_workspace_chat_mobile.png`
- `14_library_mobile.png`
