# Final Readiness & Integrity Check (`v0.9.6`)

## Verification Summary (Observed Tool Output)
- **Automated Test Suite:** `141 passed` across `tests/` in `69.57s` (`85%` statement coverage across `4013` statements in `core/`, `database/`, `modules/`).
- **Linter:** `.\venv\Scripts\ruff.exe check core database modules pages ui evaluation tests scripts` -> `All checks passed!` (`0` errors). *(Note: two untracked convenience scripts in repo root — `list_papers.py` and `show_table.py` — were left untouched per baseline guidelines.)*
- **UI Rendering:** All 11/11 Streamlit pages rendered headless with `0` exceptions (`docs/qa_screenshots/phase4/`) and refreshed light/dark/responsive screenshots stored in `assets/screenshots/` (visually inspected).
- **Release History Tags:** `v0.9.0` (Phase 0 baseline) -> `v0.9.1` (Phase 1 truthfulness) -> `v0.9.2` (Phase 2 robustness) -> `v0.9.3` (Phase 3 ingestion) -> `v0.9.4` (Phase 4 synthesis) -> `v0.9.5` (Phase 5 evaluation) -> `v0.9.6` (Phase 6 docs sync & final check).

## Open `TODO(human)` Items
1. **Real-Paper Ground-Truth Annotation (`evaluation/testset/`):** All 9 JSON templates (`*_template.json`) currently lack `"human_verified": true` and non-placeholder answers. Real benchmark P/R/F1, Retrieval P@3/Recall@3/Hit-Rate@3/MRR/nDCG@3, and RAG faithfulness remain unmeasured (`TODO(human)` in `evaluation/results.json` and `evaluation/RESULTS.md`) until human annotation is completed per `evaluation/label_kit/README.md`.
2. **Manual Table Precision Spot-Check (`docs/table_audit/summary.md`):** Rendered page PNGs with green (kept) and red (rejected) bounding boxes are saved under `docs/table_audit/`; manual inspection of table precision against the PNGs is `TODO(human)`.
3. **Optional OCR Binary (`tesseract`):** Scanned-page OCR requires the external Tesseract executable installed on `PATH`; scanned PDFs without it are flagged cleanly without fabricating text.
4. **Live Gemini API Quota:** `gemini-3.5-flash-lite` is unified and verified by name via `models.list()`, though transient `503 UNAVAILABLE` or API quota exhaustion triggers transparent extractive fallback (`generation_mode="extractive_fallback"`).
