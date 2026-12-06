# Changelog

## [v0.9.1] - 2026-12-06 (Phase 1: Truthfulness of Core Pipeline)
- **D3 (`modules/research_extraction.py`):** Removed `token_set_ratio`; implemented strict quote normalization (ligatures, smart quotes, line-break hyphenation), `min_tokens=6`, and contiguous sliding-window `fuzz.ratio >= 90.0`. Fields with empty quotes mark `verified=False` (`"No supporting quote"`); `"Not stated in paper"` marks `verified=False` (`"Not stated"`); out-of-page matches log relocation. Re-evaluating the 36 stored DB extractions drops quote-verified rate from `36/36 (100.0%)` to `34/36 (94.4%)`.
- **D4 (`core/config.py`, `modules/rag_pipeline.py`, `evaluation/calibrate_gate.py`):** Added configurable pre-LLM retrieval relevance gate (`MIN_RERANK_SCORE`, `MIN_DENSE_SCORE`) returning structured insufficient-evidence responses without calling the LLM, strict `RAGAnswerEnvelope` JSON parsing, and `evaluation/calibrate_gate.py` for empirical threshold calibration.
- **D5 (`modules/citation_verifier.py`):** Replaced chunk-wide matching and cross-paper fallback with sentence-window lexical alignment, logged adjacent-page tolerance, invalid-citation detection (`citation_invalid=True`), numeric/percentage consistency validation, optional local NLI verifier (`ENABLE_NLI_VERIFIER`), and honest `"Evidence-Aligned (Lexical)"` UI labels.
- **D6 (`core/schemas.py`, `modules/research_extraction.py`, `modules/rag_pipeline.py`, `evaluation/report.py`, `pages/`):** Added `generation_mode` (`"llm"` / `"extractive_fallback"`) with visible UI badges, non-constant evidence-based fallback confidence, and `--allow-fallback` / `health_check()` gating + metadata headers in `evaluation/report.py`.
- **D7 (`database/db_manager.py`, `modules/semantic_search.py`, `modules/bm25_search.py`, `modules/hybrid_search.py`):** Deleting a paper now rebuilds collection FAISS and BM25 indexes and invalidates active engine caches; added index/metadata length consistency checks.
- **D11 (`database/schema.sql`, `database/db_manager.py`, `modules/rag_pipeline.py`, `pages/4_Research_Chat.py`):** Added Schema Migration 3 persisting stable per-collection `paper_number` values and rendering a `Paper N = <title>` legend in chat UI and exports.
- **UI Header Fix (`ui/components.py`):** Added `badge_text` parameter alias to `page_header`, unblocking rendering of pages `3_Smart_Search` through `8_Trends_and_Export` (10/11 pages now render cleanly; `2b_Keyword_Extraction` `ImportError` tracked for cleanup).
- **Verification:** `109 passed` (`pytest -q`, 83% coverage); `ruff check` on all source/test dirs clean (`0` errors).

## [v0.9.0] - 2026-12-06 (Phase 0 Baseline)
- Recorded honest baseline audit in `docs/baseline_20261206.md`:
  - `pytest -q --cov`: 97 passed, 0 failed, 80% statement coverage (3411 stmts, 677 missed).
  - `ruff check .`: 0 errors in source directories (`core/`, `database/`, `modules/`, `pages/`, `ui/`, `evaluation/`, `tests/`); 3 lint errors in untracked root scripts (`list_papers.py`, `show_table.py`).
  - Headless Streamlit smoke test across all 11 pages saved to `docs/qa_screenshots/phase0/`: 4 pages render cleanly (`0_Dashboard`, `1_Paper_Upload`, `2_Paper_Analysis`, `9_Settings`), 7 pages crash on load (`2b_Keyword_Extraction` due to `ImportError`; `3_Smart_Search` through `8_Trends_and_Export` due to `TypeError: page_header() got an unexpected keyword argument 'badge_text'`).
  - Documented mismatches across `README.md`, `docs/PROJECT_REPORT_NOTES.md`, and `evaluation/RESULTS.md`.
