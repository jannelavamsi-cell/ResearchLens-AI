# Changelog

## [v0.9.0] - 2026-12-06 (Phase 0 Baseline)
- Recorded honest baseline audit in `docs/baseline_20261206.md`:
  - `pytest -q --cov`: 97 passed, 0 failed, 80% statement coverage (3411 stmts, 677 missed).
  - `ruff check .`: 0 errors in source directories (`core/`, `database/`, `modules/`, `pages/`, `ui/`, `evaluation/`, `tests/`); 3 lint errors in untracked root scripts (`list_papers.py`, `show_table.py`).
  - Headless Streamlit smoke test across all 11 pages saved to `docs/qa_screenshots/phase0/`: 4 pages render cleanly (`0_Dashboard`, `1_Paper_Upload`, `2_Paper_Analysis`, `9_Settings`), 7 pages crash on load (`2b_Keyword_Extraction` due to `ImportError`; `3_Smart_Search` through `8_Trends_and_Export` due to `TypeError: page_header() got an unexpected keyword argument 'badge_text'`).
  - Documented mismatches across `README.md`, `docs/PROJECT_REPORT_NOTES.md`, and `evaluation/RESULTS.md`.
