"""
Generates self-contained human annotation instructions and an annotated format example
into evaluation/label_kit/ without modifying evaluation/testset/ user sheets.
"""

import json
from pathlib import Path
from typing import Any, Dict


def build_label_kit(out_dir: str = "evaluation/label_kit") -> Dict[str, Any]:
    """Creates human annotation guide and schema example in out_dir."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    readme = """# Human Ground-Truth Labelling Kit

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
.\\venv\\Scripts\\python.exe -m evaluation.report
```
This reads ONLY files with `"human_verified": true`, computes genuine metrics with 95% bootstrap
confidence intervals, and writes `evaluation/results.json` and `evaluation/RESULTS.md`.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")

    example = {
        "filename": "example_paper.pdf",
        "human_verified": False,
        "_note": "Example format only — set human_verified=true ONLY after human verification.",
        "gold_fields": {
            "objective": "Evaluate whether adaptive RAG outperforms always-retrieving RAG on short-form QA.",
            "datasets": "RetrievalQA, HotpotQA",
        },
        "retrieval_queries": [
            {
                "query": "When does adaptive retrieval outperform always retrieving?",
                "relevant_pages": [{"filename": "example_paper.pdf", "page": 4}],
                "relevant_keywords": ["adaptive retrieval", "short-form"],
            }
        ],
        "rag_questions": [
            {
                "question": "What are the hyperparameters used in RetrievalQA Table 5?",
                "expected_answer_contains": ["temperature", "0"],
                "expected_citations": ["example_paper.pdf, p. 11"],
                "is_insufficient": False,
            }
        ],
    }
    (root / "example_schema.json").write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")
    return {"created": True, "out_dir": str(root)}


if __name__ == "__main__":
    print(build_label_kit())
