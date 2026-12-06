# Table Extraction Audit

> Rendered automatically by `scripts/audit_tables.py`. Green = kept, Red = rejected.
> Precision on real tables: **TODO(human)** (manual verification against rendered page PNGs required).

| Paper | Kept | Rejected | Annotated Pages |
| --- | ---: | ---: | --- |
| `0a5f3581f839_2024.emnlp-main.1259-paper-7.pdf` | 15 | 0 | 11 PNG(s) |
| `87cf21366266_2024.findings-acl.415-paper-6.pdf` | 11 | 0 | 5 PNG(s) |
| `a1720d6046f6_Research paper-4.pdf` | 3 | 0 | 2 PNG(s) |
| `2cf4d90f9981_research paper-2.pdf` | 4 | 2 | 5 PNG(s) |
| `a385b15ff627_research paper-3.pdf` | 8 | 3 | 8 PNG(s) |
| `8c9c6a50c683_research paper-5.pdf` | 3 | 2 | 2 PNG(s) |

## Rejection Details

- **0a5f3581f839_2024.emnlp-main.1259-paper-7.pdf**: kept=15, rejected=0
- **87cf21366266_2024.findings-acl.415-paper-6.pdf**: kept=11, rejected=0
- **a1720d6046f6_Research paper-4.pdf**: kept=3, rejected=0
- **2cf4d90f9981_research paper-2.pdf**: kept=4, rejected=2
  - rejected: `Algorithm/pseudocode box detected instead of data table`
  - rejected: `Contains 2 narrative prose sentence cell(s); misdetected paragraph`
- **a385b15ff627_research paper-3.pdf**: kept=8, rejected=3
  - rejected: `Contains 2 narrative prose sentence cell(s); misdetected paragraph`
  - rejected: `Contains 11 narrative prose sentence cell(s); misdetected paragraph`
  - rejected: `Contains 7 narrative prose sentence cell(s); misdetected paragraph`
- **8c9c6a50c683_research paper-5.pdf**: kept=3, rejected=2
  - rejected: `Fewer than 2 rows (total=1)`
  - rejected: `Fewer than 2 rows (total=1)`
