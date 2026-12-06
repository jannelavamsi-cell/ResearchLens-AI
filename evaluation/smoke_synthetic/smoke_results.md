# ResearchLens AI: Synthetic Pipeline Smoke Check

> **SYNTHETIC PIPELINE SMOKE CHECK ONLY — NOT REAL-PAPER BENCHMARK METRICS**
> **Evaluated Collection:** `Default Workspace` (ID: `default-collection`)
> **Provider / Model:** `gemini` / `gemini-3.5-flash-lite`
> **Date:** `2026-12-06 10:14 UTC` | **Git Commit:** `dfe12d2`
> **Embedding Model:** `BAAI/bge-small-en-v1.5` | **Cross-Encoder:** `ms-marco-MiniLM-L-6-v2`
> **Label Source:** Synthetic smoke fixture (`evaluation/testset/gold_testset.json`)
> **Sample Size:** 3 papers, 4 retrieval queries, 4 RAG questions

> [!WARNING]
> **Small Sample Size Warning:** Only `4` retrieval queries evaluated (`n < 20`). Treat percentages carefully alongside the reported 95% bootstrap confidence intervals.

## 1. Information Retrieval Ablation Study (Precision@3, Recall@3, Hit-Rate@3, MRR, nDCG@3)

| Retrieval Pipeline | Precision@3 (95% CI) | Recall@3 (95% CI) | Hit-Rate@3 | MRR (95% CI) | nDCG@3 (95% CI) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Dense Only** | 0.667 [0.25, 1.00] | 0.750 [0.25, 1.00] | 0.750 | 0.625 [0.25, 1.00] | 0.673 [0.25, 1.00] |
| **BM25 Only** | 0.750 [0.25, 1.00] | 0.750 [0.25, 1.00] | 0.750 | 0.750 [0.25, 1.00] | 0.750 [0.25, 1.00] |
| **Hybrid (RRF)** | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 1.000 | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] |
| **Hybrid + Reranker** | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 1.000 | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] |

## 2. Evidence-Grounded Extraction Benchmark

- **Overall Macro P / R / F1:** `0.053` / `0.206` / `0.074`
- **Evidence Quote Verification Accuracy:** `100.0%` (n=21)

| Research Component | Precision | Recall | F1-Score | Support |
|:---|:---:|:---:|:---:|:---:|
| **objective** | 0.019 | 0.111 | 0.032 | 3 |
| **methodology** | 0.054 | 0.500 | 0.096 | 3 |
| **datasets** | 0.000 | 0.000 | 0.000 | 3 |
| **algorithms** | 0.000 | 0.000 | 0.000 | 3 |
| **metrics** | 0.222 | 0.333 | 0.267 | 3 |
| **results** | 0.000 | 0.000 | 0.000 | 3 |
| **limitations** | 0.073 | 0.500 | 0.127 | 3 |

## 3. Conversational RAG Faithfulness & Citation Accuracy

- **Answer Faithfulness (Supported Claims):** `100.0%`
- **Citation Grounding Accuracy:** `100.0%`
- **Insufficient Evidence Detection Accuracy:** `100.0%`
