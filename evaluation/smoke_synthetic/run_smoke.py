"""
Runs the isolated synthetic pipeline smoke check on gold_testset.json.
Results are tagged clearly as synthetic sanity checks and never overwrite RESULTS.md.
"""

import json
from pathlib import Path
from typing import Any, Dict

from evaluation.report import run_evaluation_suite


def run_synthetic_smoke(
    gold_path: str = "evaluation/testset/gold_testset.json",
    output_md_path: str = "evaluation/smoke_synthetic/smoke_results.md",
    output_json_path: str = "evaluation/smoke_synthetic/smoke_results.json",
    allow_fallback: bool = True,
) -> Dict[str, Any]:
    """Executes synthetic smoke suite and persists JSON + Markdown summaries."""
    res = run_evaluation_suite(
        gold_path=gold_path,
        output_path=output_md_path,
        allow_fallback=allow_fallback,
    )
    out_p = Path(output_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    summary = run_synthetic_smoke(allow_fallback=True)
    print("Synthetic smoke completed. Retrieval modes:", list(summary["retrieval"].keys()))
