# ResearchLens AI (ResearchMind Backend Edition)

An intelligent, evidence-grounded research paper analysis, hybrid RAG search, comparison, and literature review platform combining the **ResearchLens AI** SaaS multipage UI with the lightweight **ResearchMind** backend (`google-genai` + PyMuPDF + SQLite FTS5 + NumPy hybrid RRF search).

## Architecture Overview

- **UI Shell & Pages (`app.py`, `ui/`, `pages/`):**
  - Workspace switcher (`Active Workspace`), Executive Dashboard, Multi-PDF Upload & Library Management, 9-Component Grounded Analysis, Keyword Intelligence Hub, Smart Hybrid Search, Grounded AI Research Chat, Cross-Paper Comparison Matrix, Academic Literature Review Draft, Research Gaps Discovery, Corpus Trends & Multi-Format Export (`.md`, `.docx`, `.pdf`, `.bib`), and Settings.
- **Backend (`researchmind/`):**
  - `researchmind/config.py`: `.env` + `data/settings.json` configuration.
  - `researchmind/gemini.py`: Official `google-genai` SDK wrapper (retries, model fallback, batched embeddings, Gemini Vision OCR).
  - `researchmind/db.py`: SQLite + FTS5 storage (workspaces, papers, pages, chunks + float32 embeddings, structured extractions, keywords, results tables, chat sessions).
  - `researchmind/parser.py` & `chunker.py`: PyMuPDF parser (with table extraction & OCR fallback hook) + section-aware overlapping chunker.
  - `researchmind/ingest.py`: End-to-end SHA-256 deduplicated ingestion pipeline.
  - `researchmind/search.py`: Hybrid search (Gemini embeddings + SQLite FTS5 BM25 + RRF fusion + lexical proximity reranker, with offline TF-IDF fallback).
  - `researchmind/rag.py` & `verify.py`: Grounded RAG Q&A with sentence-level claim verification and DOI reference lookup.
  - `researchmind/analysis.py` & `export.py`: 9-component extraction, keywords, comparison matrix, literature review synthesis, gap discovery, and DOCX/PDF/Markdown/BibTeX compilation.

## Quick Start

1. Create & activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your `GOOGLE_API_KEY` (or configure it inside the app on **Settings**). Note: core parsing, search, analysis, and exports also gracefully fall back offline without a key.
3. Run the app:
   ```bash
   streamlit run app.py
   ```
   Or double-click `run.bat` on Windows / run `./run.sh` on Linux/macOS.
