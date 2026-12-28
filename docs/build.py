"""Build the PDFs. Run with: uv run --group docs python docs/build.py"""

from pathlib import Path

import typst

DOCS = Path(__file__).parent

for name in ("mathematical_model", "savings_heuristic"):
    typst.compile(DOCS / f"{name}.typ", output=DOCS / f"{name}.pdf", root=DOCS.parent)
