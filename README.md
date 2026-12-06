# ResearchLens AI 🔬
> **Intelligent Research-Paper Analysis & Comparative Literature Review System**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B.svg)](https://streamlit.io)
[![Test Suite](https://img.shields.io/badge/pytest-141%20passed-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-85%25-green.svg)](tests/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ResearchLens AI is a modern, college-level, and production-grade document intelligence system engineered for academic literature research and multi-paper comparative analysis. Built with an AI-SaaS presentation layer, it lets researchers upload multi-page research PDFs to automatically extract structured research components, run hybrid semantic search, perform grounded conversational QA with verifiable page citations, generate faithful cross-paper comparison matrices, discover author-declared research gaps, and synthesize structured literature reviews.

**Core Principle: Grounded, Verifiable Output.** Every extracted component, answer sentence, and comparative claim is tied to physical 1-indexed page citations and verified against source text using token-level fuzzy matching and an automated verification judge.

---

## 📸 Visual Tour & Modern AI-SaaS Interface

| Page / Capability | Interface Preview |
|---|---|
| **0. Interactive Dashboard (Light Mode)** | ![Dashboard Light](assets/screenshots/00_dashboard_saas.png) |
| **0. Interactive Dashboard (Dark Mode)** | ![Dashboard Dark](assets/screenshots/00_dashboard_saas_dark.png) |
| **1. PDF Upload & Multi-Stage Processing** | ![PDF Upload](assets/screenshots/01_paper_upload.png) |
| **2. Paper Analysis & Grounded Components** | ![Paper Analysis](assets/screenshots/02_paper_analysis.png) |
| **2b. Dedicated Keyword Extraction Hub** | ![Keyword Extraction](assets/screenshots/02b_keyword_extraction.png) |
| **3. Smart Hybrid Search (FAISS + BM25 + RRF)** | ![Smart Search](assets/screenshots/03_smart_search.png) |
| **4. Grounded Research Chat Assistant** | ![Research Chat](assets/screenshots/04_research_chat.png) |
| **5. Cross-Paper Comparison & Benchmark Guard** | ![Paper Comparison](assets/screenshots/05_paper_comparison.png) |
| **6. Academic Literature Review Draft** | ![Literature Review](assets/screenshots/06_literature_review.png) |
| **7. Research Gaps & Thesis Proposal Mining** | ![Research Gaps](assets/screenshots/07_research_gaps.png) |
| **8. Research Trends & Unified Export Center** | ![Trends & Export](assets/screenshots/08_trends_and_export.png) |
| **9. System Settings & Live Health Diagnostics** | ![Settings](assets/screenshots/09_settings.png) |

---

## 🌟 Key Capabilities & Innovations

- **Provider-Agnostic LLM Engine:** Seamlessly toggle between Google Gemini API (cloud free tier), local Ollama (100% offline privacy mode), or any OpenAI-compatible API.
- **Two-Column Aware PDF Ingestion:** Resolves multi-column reading flow, strips repetitive headers/footers (>60% page frequency), fixes line-break hyphenations, and preserves physical 1-indexed pages.
- **Section-Aware Demarcation:** Detects academic headings (`Abstract`, `Methodology`, `Results`, `Limitations`, `Conclusion`) supporting multi-level and roman numeral formats (`3.1 Proposed Framework`). Chunks never span section boundaries.
- **Fuzzy Evidence Grounding:** Extracted components include verbatim evidence quotes and physical page numbers, checked by rapid token-level fuzzy matching with visual 🟢 Verified / 🟡 Unverified badges.
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF $k=60$):** Combines dense semantic vectors (`BAAI/bge-small-en-v1.5` on FAISS IndexFlatIP) with sparse lexical retrieval (`rank-bm25`), reranked by `ms-marco-MiniLM-L-6-v2`.
- **Benchmark Comparability Guards:** Detects when compared papers evaluate on disparate benchmarks (e.g. MMLongBench vs HotpotQA) and issues prominent scientific warnings forbidding invalid direct rankings.
- **Academic Export:** Multi-format report export to Markdown (.md), Microsoft Word (.docx), PDF, and BibTeX (.bib) citations.

---

## 📐 System Architecture

```mermaid
flowchart TD
    subgraph UI["Presentation Layer (Streamlit + Modern Academic UI)"]
        Pages["app.py & pages/1-8 (Upload, Analysis, Search, Chat, Comparison, Review, Gaps, Trends)"]
    end

    subgraph Ingestion["Document Ingestion & Preprocessing"]
        PDF["PyMuPDF (fitz)"] --> Layout["2-Column Sorter + Dehyphenation + Header/Footer Strip"]
        Layout --> Sections["Section Demarcator"]
        Sections --> ChunkEngine["Section-Aware Chunker (300-400 tokens)"]
        Layout --> TableNorm["Table Normalizer (CanonicalTable Schema)"]
    end

    subgraph Hybrid["Hybrid Retrieval & NLP Layer"]
        ChunkEngine --> KeyEngine["KeyBERT + Academic Domain Stopwords"]
        ChunkEngine --> SpaCy["spaCy Scientific Entity Matcher"]
        ChunkEngine --> Embed["BAAI/bge-small-en-v1.5 -> FAISS IP"]
        ChunkEngine --> BM25["Okapi BM25 Indexer"]
        Embed & BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
        RRF --> Reranker["ms-marco-MiniLM-L-6-v2 Cross-Encoder"]
    end

    subgraph AI["Grounded Intelligence Layer (LLMClient)"]
        Reranker --> RAGPrompt["Anti-Injection Evidence Prompting"]
        RAGPrompt --> LLM["LLM (Gemini / Ollama / OpenAI)"]
        LLM --> ClaimJudge["Automated Citation & Claim Verification Judge"]
        LLM --> CompEngine["Cross-Paper Matrix + Comparability Guard"]
        LLM --> GapEngine["Limitation Cluster & Gap Opportunity Synthesizer"]
    end

    subgraph Storage["Storage & Persistence"]
        DB[("SQLite database/researchlens.db (Schema Migrations)")]
        Disk[("Persistent FAISS Index data/indexes/")]
    end

    UI <--> Ingestion
    Ingestion --> Storage
    Hybrid --> Storage
    UI <--> Hybrid
    UI <--> AI
```

---

## 📊 Empirical Evaluation & Ablation Study

<!-- SYNC_EVAL_START -->
> **Evaluation Status:** `Refused — Incomplete Human Labels (TODO(human))`  
> **Last Checked:** `2026-12-06 10:38 UTC` (`fa6465f`)

No real-paper annotation files in `evaluation/testset/` are currently marked `"human_verified": true` with non-placeholder labels. Real benchmark scores are intentionally **not fabricated**:

| Suite | Metrics | Real-Paper Status |
| --- | --- | --- |
| Retrieval Ablation (Dense / BM25 / Hybrid / Rerank) | Precision@3, Recall@3, Hit-Rate@3, MRR, nDCG@3 | `TODO(human)` — Awaiting human relevance judgments |
| Grounded Extraction (9 Fields) | Macro P / R / F1, Quote Verification | `TODO(human)` — Awaiting human gold fields |
| Conversational RAG Faithfulness | Support Score, Citations, Unanswerable Rate | `TODO(human)` — Awaiting human QA set |

Unverified template files detected: `9` (see [evaluation/RESULTS.md](evaluation/RESULTS.md) and [evaluation/label_kit/README.md](evaluation/label_kit/README.md)). Pipeline sanity tests on synthetic fixtures live separately in [evaluation/smoke_synthetic/smoke_results.md](evaluation/smoke_synthetic/smoke_results.md).
<!-- SYNC_EVAL_END -->

See [evaluation/RESULTS.md](evaluation/RESULTS.md) for status, missing human-verified sheets, and instructions.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.11+
- Git
- (Optional) [Ollama](https://ollama.com/) for 100% offline local LLM execution

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/jannelavamsi-cell/ResearchLens-AI.git
cd ResearchLens-AI

# Create virtual environment
python -m venv venv

# Activate environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m spacy download en_core_web_sm

# Pre-download HuggingFace embedding & reranker models (prints disk usage)
# Windows:
.\venv\Scripts\python.exe scripts\download_models.py
# Linux / macOS:
python scripts/download_models.py
```

### 3. Configuration
Copy `.env.example` to `.env`:
```bash
# Windows (PowerShell): Copy-Item .env.example .env
# Linux / macOS:
cp .env.example .env
```
Configure your preferred LLM provider:
```env
# Option A: Google Gemini (Free Tier)
# Pick a Gemini model name that your API key can access today (verify in Settings -> List Available Gemini Models)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Option B: Local Ollama (Offline, Zero Data Leakage)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# Option C: OpenAI-Compatible Endpoint
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

### 4. Run the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Testing & Verification

```powershell
# Windows (PowerShell)
.\venv\Scripts\python.exe -m pytest -q --cov --cov-report=term-missing
.\venv\Scripts\ruff.exe check core database modules pages ui evaluation tests scripts
.\venv\Scripts\python.exe -m evaluation.report
.\venv\Scripts\python.exe scripts\sync_docs.py
```

```bash
# Linux / macOS
pytest -q --cov --cov-report=term-missing
ruff check core database modules pages ui evaluation tests scripts
python -m evaluation.report
python scripts/sync_docs.py
```

---

## ⚠️ Known Limitations

- **Human Benchmark Ground Truth (`TODO(human)`):** No real-paper annotations in `evaluation/testset/` have `"human_verified": true` yet; real-paper precision/recall/F1 and retrieval metrics will remain unreported (`TODO(human)`) until annotated by a human reviewer.
- **OCR Requires Tesseract Binary:** Scanned PDF pages without embedded text trigger a scanned-page warning; automatic OCR requires the external `tesseract` system binary installed on `PATH`.
- **Borderless / Vector-Chart Tables:** PyMuPDF `find_tables()` primarily recovers ruled/grid tables; borderless multi-line merged tables use conservative word-position reconstruction with a refusal gate (`normalization_reliable=false` when ambiguous), while pure vector plots without captions remain challenging.
- **Extractive Fallback vs Live LLM:** When cloud/local LLM credentials are absent or failing, extraction and RAG switch transparently to lexical extractive fallback (`generation_mode="extractive_fallback"`), visibly flagged in both UI badges and evaluation reports.

---

## 📁 Repository Structure

```
ResearchLens-AI/
├── app.py                      # Main landing page & collection manager
├── core/                       # Core engine abstractions
│   ├── config.py               # Application configuration & env loader
│   ├── llm.py                  # Multi-backend LLM client (Gemini/Ollama/OpenAI)
│   └── schemas.py              # Canonical Pydantic schemas (CanonicalTable, Chunks, etc.)
├── database/                   # Persistence & schema migrations
│   └── db_manager.py           # SQLite connection, versioned migrations & DAO methods
├── modules/                    # NLP & Scientific intelligence modules
│   ├── pdf_processor.py        # Two-column layout parsing & PyMuPDF extraction
│   ├── text_preprocessing.py   # Header/footer stripping & dehyphenation
│   ├── section_detection.py    # Multi-level heading regex & academic synonyms
│   ├── chunking.py             # Section-bounded token chunker
│   ├── embeddings.py           # HuggingFace BAAI/bge-small-en-v1.5 wrapper
│   ├── semantic_search.py      # FAISS IndexFlatIP vector engine
│   ├── bm25_search.py          # Okapi BM25 lexical engine
│   ├── hybrid_search.py        # Reciprocal Rank Fusion (RRF k=60)
│   ├── reranking.py            # ms-marco-MiniLM-L-6-v2 Cross-Encoder
│   ├── results_tables.py       # Canonical table normalizer & results classifier
│   ├── research_extraction.py  # Structured component extraction & spaCy Matcher
│   ├── keyword_extraction.py   # KeyBERT + domain academic stopword filter
│   ├── rag_pipeline.py         # Grounded RAG with query rewriting
│   ├── citation_verifier.py    # Claim-level citation verification judge
│   ├── paper_comparison.py     # Side-by-side matrix & comparability guard
│   ├── literature_review.py    # Thematic clustering & review drafting
│   ├── research_gap.py         # Author-declared limitation aggregator
│   ├── references.py           # IEEE, APA, and BibTeX citation formatter
│   └── export_generator.py     # DOCX, Markdown, and PDF export engine
├── pages/                      # Streamlit application pages (1 to 9 + 2b)
├── ui/                         # Modern academic UI design system
│   ├── theme.py                # CSS design tokens & responsive styling
│   └── components.py           # Reusable cards, citation pills, verification badges
├── evaluation/                 # Reproducible benchmark harness
│   ├── report.py               # Honest human-verified evaluator (refuses if 0 human labels)
│   ├── smoke_synthetic/        # Isolated synthetic fixture sanity check
│   ├── label_kit/              # Instructions & schema for human annotation
│   ├── generate_label_template.py # Ground-truth sheet generator
│   └── RESULTS.md              # Honest evaluation status / verified metrics
├── docs/                       # Project documentation & reports
│   ├── ARCHITECTURE.md         # Full system architecture specification
│   ├── DECISIONS.md            # Technical decisions log
│   ├── USER_GUIDE.md           # Step-by-step end-user manual
│   ├── REPORT_FIXES.md         # Discrepancy audit & documentation fixes
│   ├── PROJECT_REPORT_NOTES.md # Academic report notes (synced from results.json)
│   └── qa_screenshots/         # Automated UI verification screenshots
└── tests/                      # Automated test suite (140 tests)
```

---

## 📚 Documentation & Further Reading

- [System Architecture](docs/ARCHITECTURE.md): Comprehensive architectural blueprints and data pipelines.
- [Technical Decisions](docs/DECISIONS.md): 16 engineering decisions, trade-offs, and justifications.
- [User Guide](docs/USER_GUIDE.md): Detailed usage instructions for every feature and page.
- [Project Report Notes](docs/PROJECT_REPORT_NOTES.md): Ready-to-adapt academic report sections, problem statement, and specifications.
- [Evaluation Results](evaluation/RESULTS.md): Empirical ablation study tables and discussion.

---

## 📄 License

This project is open-source and intended for academic, research, and educational purposes.
