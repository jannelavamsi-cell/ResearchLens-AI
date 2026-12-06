# Human Ground-Truth Labelling Kit

ResearchLens AI refuses to fabricate benchmark metrics or use synthetic LLM-generated labels
as evaluation ground truth. To compute real-paper Extraction P/R/F1, Retrieval P@3/Recall@3/MRR/nDCG@3,
and RAG faithfulness metrics:

## Step 1: Open the Blank Sheets in `evaluation/testset/`
Each real paper PDF has a `<paper>_labelling_sheet.md` guide and `<paper>_template.json` file.

## Step 2: Fill Real Verbatim Ground Truth in `<paper>_template.json`
1. Replace `"FILL_ME"` in `gold_fields` with accurate concise answers grounded in the PDF.
   Use `"Not stated in paper"` when a field does not appear.
2. Replace `"FILL_VERBATIM_QUOTE"` and set the 1-indexed physical `page`.
3. Add real `retrieval_queries` including `"relevant_pages": [{"filename": "<pdf>", "page": <int>}]`.
4. Add `rag_questions` including unanswerable questions (`"is_insufficient": true`).
5. Add `"human_verified": true` at the top level of each completed JSON file.

## Step 3: Run the Honest Scorer
```powershell
.\venv\Scripts\python.exe -m evaluation.report
```
This reads ONLY files with `"human_verified": true`, computes genuine metrics with 95% bootstrap
confidence intervals, and writes `evaluation/results.json` and `evaluation/RESULTS.md`.
