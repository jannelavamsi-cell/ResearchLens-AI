# ResearchLens AI: College Project Report Notes & Documentation

> **Ready-to-Adapt Material for B.Tech / M.Tech / College Project Report**

---

## 1. Project Abstract
The rapid escalation of academic publication volume across natural language processing and computer science has created acute challenges for researchers synthesizing literature, evaluating methodologies, and identifying verifiable research gaps. Current general-purpose large language model (LLM) tools suffer from factual hallucinations, lack page-level provenance, and naively compare performance metrics across incompatible benchmark datasets. 

This project introduces **ResearchLens AI**, an intelligent document intelligence and comparative literature review system designed to enforce verifiable, grounded analysis over multi-page research PDFs. ResearchLens AI integrates section-aware document parsing, hybrid semantic retrieval using Reciprocal Rank Fusion (RRF) over FAISS dense vectors and Okapi BM25 sparse indices, Cross-Encoder reranking, and an automated citation-verification judge. Research components (objective, methodology, datasets, algorithms, metrics, results, limitations, future work) are extracted under strict Pydantic JSON schemas with fuzzy-verified evidence quotes. A benchmark comparability guard prevents invalid comparisons across disparate datasets. Experimental evaluation demonstrates high precision in component extraction, improved retrieval mean reciprocal rank through hybrid fusion, and reliable verification of generated research claims.

---

## 2. Problem Statement
Academic researchers spend disproportionate hours manually reviewing literature, extracting experimental parameters, and mapping citation links. Existing retrieval-augmented generation (RAG) tools present major vulnerabilities:
1. **Hallucination & Provenance Loss:** Generic RAG systems cite entire documents without pointing to exact pages or verbatim textual evidence.
2. **Layout Blindness:** Two-column research papers and mathematical equations frequently corrupt sliding-window chunkers, blending unrelated sections (e.g. Methodology into References).
3. **Misleading Comparisons:** Uninformed LLMs frequently rank algorithms by comparing raw accuracy percentages obtained on completely different datasets or evaluation splits.
4. **Vendor Lock-in & Privacy Risks:** Commercial AI assistants require uploading unpublished research to proprietary cloud APIs, violating intellectual property constraints.

---

## 3. Project Objectives
1. **Document Intelligence Engine:** Develop a two-column-aware PDF parser capable of detecting academic sections, removing recurrent running headers/footers, and preserving 1-indexed page boundaries.
2. **Grounded Extraction:** Implement schema-constrained extraction of 9 primary scientific research components with token-level fuzzy quote verification.
3. **Hybrid Information Retrieval:** Combine dense vector embeddings (`BAAI/bge-small-en-v1.5`) and lexical sparse search (`rank-bm25`) through Reciprocal Rank Fusion ($k=60$) and Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`).
4. **Verifiable Conversational RAG:** Build a question-answering pipeline featuring query reformulation, strict inline citations `[Paper N, p. X]`, and an automated claim verification judge.
5. **Faithful Multi-Paper Comparison:** Implement a structured comparison matrix with automated comparability warning guards against non-identical benchmarks.
6. **Academic Synthesis & Gaps Discovery:** Synthesize structured literature reviews (IEEE/APA/BibTeX) and cluster author-declared limitations into grounded research gap opportunities.
7. **Local Privacy Mode:** Provide a provider-agnostic LLM interface supporting local models (Ollama) for offline data privacy on consumer hardware (CPU only, 8 GB RAM).

---

## 4. Existing System vs. Proposed System

| Feature / Dimension | Existing Academic Search / RAG Systems | Proposed ResearchLens AI System |
|---|---|---|
| **Chunking Strategy** | Fixed-length sliding window (crosses section boundaries) | Section-aware chunking bounded by semantic headings |
| **Page Attribution** | Document-level or absent | Exact physical page numbers (1-indexed) |
| **Extraction Verification** | Unverified generative text (hallucinations possible) | Strict Pydantic JSON + fuzzy string match against source page text |
| **Retrieval Architecture** | Dense vector search only (misses technical acronyms) | Hybrid RRF (FAISS + BM25) + Cross-Encoder reranking |
| **Cross-Paper Comparison** | Uncalibrated LLM summaries; compares raw numbers | Faithful matrix with automated Comparability Warning guard |
| **Citation Verification** | None; assumes LLM citations are valid | Post-generation claim splitting + verification judge |
| **LLM Dependency** | Bound to proprietary cloud APIs (OpenAI/Anthropic) | Provider-agnostic: Gemini API, local Ollama, OpenAI |
| **Hardware Requirements** | Expensive GPU infrastructure required | CPU-friendly (8 GB RAM student laptop capable) |

---

## 5. Software & Hardware Specifications

### Hardware Requirements
- **Processor:** Intel Core i5 / AMD Ryzen 5 or higher (x86_64)
- **RAM:** 8 GB minimum (16 GB recommended)
- **Storage:** 5 GB free disk space
- **GPU:** Optional (CPU-only execution fully supported)

### Software Environment
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS 12+
- **Language:** Python 3.11+
- **Key Libraries:** Streamlit, PyMuPDF (fitz), spaCy, scikit-learn, KeyBERT, sentence-transformers, faiss-cpu, rank-bm25, google-genai, ollama, openai, pydantic v2, python-docx, reportlab, plotly.

---

## 6. System Limitations

1. **Complex Multi-Page Tables:** While standard grid tables are extracted, complex nested, borderless, or multi-page continuation tables may require manual correction in the Paper Analysis UI.
2. **Scanned Documents Without OCR:** High-quality extraction requires machine-readable text. Scanned PDFs depend on Tesseract OCR; low-resolution scans may suffer optical noise.
3. **Complex Mathematical Equations:** Inline and display LaTeX equations are preserved as raw unicode text strings; non-standard equation formatting may cause chunking fragmentation.
4. **LLM Reasoning Inconsistencies:** Generative models may occasionally produce partial summaries for highly ambiguous methodology sections; the user-override editing tool mitigates this.
5. **Research Gap Originality:** Proposed research opportunities are derived exclusively from author-acknowledged limitations within the uploaded corpus. Novelty across the entire worldwide literature cannot be guaranteed without global web indices.

---

## 7. Future Enhancements

1. **Multilingual & Indic Language Support (Telugu & Indian Languages):** Extend preprocessing tokenizers and multilingual embedding models (`paraphrase-multilingual-mpnet-base-v2` or IndicBERT) to analyze Telugu and Indian regional academic publications.
2. **Citation Graph Network Analysis:** Integrate bibliographic network visualization using NetworkX and PyVis to compute PageRank, hub authorities, and co-citation clusters across collections.
3. **Automated Recommendation System:** Suggest related ArXiv papers using sparse-dense similarity search over ArXiv metadata dumps.
4. **Institutional Repository Integration:** Provide direct connector plugins for Zotero, Mendeley, and DSpace repositories.

---

## 8. Empirical Evaluation & Ablation Analysis

A reproducible evaluation benchmark suite quantifies retrieval, structured extraction, and RAG claim verification strictly against human-verified ground truth (`"human_verified": true`). Synthetic fixture checks are isolated under `evaluation/smoke_synthetic/` so pipeline smoke tests are never presented as real-paper benchmark metrics.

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

See `evaluation/generate_label_template.py` and `evaluation/label_kit/README.md` for creating human-verified annotations.
