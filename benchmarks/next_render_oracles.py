"""Render the audited figures from the two development receipts."""
from pathlib import Path
from benchmarks.next_oracle_report import main

derived = Path("results/derived/E3-figure-audit-001")
for name,suffix,title in (
    ("initial","","Development prompts at generation start"),
    ("offset12","-offset12","Same development prompts after 12 output tokens"),
):
    main(Path(f"results/raw/E3-Q8-dev{suffix}-oracle-001"), derived/name,title)
