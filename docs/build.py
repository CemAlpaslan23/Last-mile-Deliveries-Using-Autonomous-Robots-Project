"""Build the PDF. Run with: uv run --group docs python docs/build.py"""

from pathlib import Path

import typst

DOCS = Path(__file__).parent

typst.compile(DOCS / "methods.typ", output=DOCS / "methods.pdf", root=DOCS.parent)
