# ResearchLens AI: Empirical Evaluation & Ablation Results

> **Status:** `Refused — Incomplete Human Labels` (**TODO(human)**)
> **Date:** `2026-12-06 10:14 UTC` | **Git Commit:** `dfe12d2`
> **Human-Verified Test Directory:** `evaluation/testset` (`0` papers, `0` queries, `0` RAG questions)

## Why Metrics Are Not Reported

No real-paper ground-truth files in `evaluation/testset/` are currently marked `"human_verified": true` with non-placeholder answers. Per project scientific integrity rules, synthetic fixture numbers are isolated under `evaluation/smoke_synthetic/` and are **not** reported as benchmark metrics.

| Benchmark Suite | Metric | Status |
| --- | --- | --- |
| Retrieval Ablation (Dense / BM25 / Hybrid / Rerank) | Precision@3, Recall@3, Hit-Rate@3, MRR, nDCG@3 | `TODO(human)` — Not reported (0 verified queries) |
| Grounded Component Extraction | Per-field Precision, Recall, F1 | `TODO(human)` — Not reported (0 verified papers) |
| Conversational RAG Faithfulness | Answer Support, Citations, Unanswerable Rate | `TODO(human)` — Not reported (0 verified questions) |

## Missing / Unverified Annotation Sheets

- `evaluation\testset\2024.emnlp-main.1259-paper-7_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\2024.findings-acl.415-paper-6_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\paper_1_medical_nlp_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\paper_2_citation_gnn_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\paper_3_hybrid_ir_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\research paper-2_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\research paper-3_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\Research paper-4_template.json` (`human_verified != true` or blank `FILL_ME` fields)
- `evaluation\testset\research paper-5_template.json` (`human_verified != true` or blank `FILL_ME` fields)

## How to Complete Evaluation (`TODO(human)`)

1. See `evaluation/label_kit/README.md` for annotation instructions.
2. Fill the JSON templates in `evaluation/testset/` (or annotated copies) and set `"human_verified": true`.
3. Re-run `.\venv\Scripts\python.exe -m evaluation.report`.
