# Query Nest — Dark Editorial Design System

## 1. Design Philosophy
Query Nest adopts a **dark editorial research-lab** aesthetic inspired by high-contrast monograph typography and calm analytical tools. It rejects neon SaaS gradients, floating glass blobs, and cluttered dashboards in favor of obsidian surfaces, hairline dividers, editorial serif/sans hierarchy, and unmistakable evidence provenance.

## 2. Color Tokens
Defined in `frontend/static/css/tokens.css` (and shared across the Landing Page and Research Workspace):

| Token | Value | Purpose |
|---|---|---|
| `--bg` | `#090909` | Primary obsidian canvas |
| `--surface` | `#111214` | Primary cards, sidebar, inspector drawer |
| `--surface-elevated` | `#191a1d` | Inputs, nested evidence blocks, table headers |
| `--surface-hover` | `#202124` | Interactive row and control hover states |
| `--text-primary` | `#f4f2ee` | Warm editorial off-white primary ink |
| `--text-secondary` | `#a0a0a0` | Supporting prose, metadata, secondary labels |
| `--text-muted` | `#6e6e6e` | Captions, placeholders, timestamps |
| `--border` | `#292929` | Primary structural hairline dividers |
| `--border-subtle` | `#202020` | Inner row separators and quiet grids |
| `--accent` | `#a78bfa` | Restrained violet for active states, citations, primary CTAs |
| `--accent-muted` | `#7565a7` | Subtle violet borders and tint |
| `--success` | `#85b89a` | Muted sage for `SUPPORTED`, `indexed`, `Direct` |
| `--warning` | `#d5b477` | Muted ochre for `PARTIALLY SUPPORTED`, `Inferred`, caveats |
| `--danger` | `#d78b8b` | Muted rose for `CONTRADICTED`, `failed`, destructive actions |

*(A low-glare Light Paper optional reader mode is also supported via `[data-theme="light"]` in Settings without altering the default dark editorial identity.)*

## 3. Typography
- **Editorial Serif / Italic Display**: `'Instrument Serif', Georgia, serif` — used for hero italic leads (*"Research with"*), subtle italic nav accents, and page headings.
- **Heavy Editorial Display**: `'Fraunces', Georgia, serif` (weight `700`) — used for high-contrast display conclusions (**"evidence."**, **"assumptions."**).
- **Application UI & Reading Body**: `'Inter', system-ui, sans-serif` — clean, crisp legibility for research summaries, tables, controls, and multi-turn answers.
- **Technical Monospace**: `'JetBrains Mono', ui-monospace, monospace` — used strictly for chunk IDs (`4e5b2ddc8905_c0002`), citation tags (`[C1]`), retrieval scores, and file extensions.

## 4. Spacing & Layout Grid
- **8px base scale** (`0.5rem`, `0.75rem`, `1rem`, `1.25rem`, `1.5rem`, `2rem`, `3rem`).
- **Desktop (`> 1200px`)**: `248px` left navigation rail + fluid center workspace (`minmax(0, 1fr)`) + `380px` collapsible Evidence Inspector panel.
- **Tablet (`860px – 1200px`)**: Collapsible rail + fluid workspace + slide-over Evidence Inspector drawer.
- **Mobile (`< 860px`)**: Single-column workspace with slide-in navigation drawer, full-width responsive controls, horizontally scrollable tables, and full-height Evidence Inspector sheet with zero horizontal body overflow.

## 5. Core Reusable Components
- **Navigation Rail**: Grouped into `Main` (`Overview`, `Research Chat`, `Document Library`), `Analysis` (`Claim Verification`, `Contradiction Lab`, `Knowledge Graph`), `Intelligence` (`Research Gap Explorer`, `Methodology Comparison`, `Research Timeline`), and `System` (`Settings`).
- **Editorial Section Headers**: Kicker uppercase monospace label + serif page title + single-line description.
- **Citation Chips (`[C1]`) & Source Pills**: Hairline-bordered monospace triggers with restrained violet hover/active focus that open the exact verbatim source passage in the Evidence Inspector.
- **Evidence Inspector**: Displays citation ID, chunk ID, document title/filename, page/sheet/section location, Vector/BM25/Hybrid RRF/Cross-Encoder scores, and full verbatim passage text.
- **Verdict & Status Badges**: Semantic muted sage (`SUPPORTED`), ochre (`PARTIALLY SUPPORTED`), rose (`CONTRADICTED`), and neutral charcoal (`INSUFFICIENT EVIDENCE`).

## 6. Motion & Accessibility
- Subtle `150ms` border/surface transitions, gentle panel entrance fade (`200ms`), and `@media (prefers-reduced-motion: reduce)` suppression.
- Visible `2px solid var(--accent)` keyboard focus rings (`:focus-visible`) on every button, link, input, and citation chip.
