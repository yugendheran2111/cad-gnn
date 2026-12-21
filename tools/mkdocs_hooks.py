"""MkDocs hooks for the CAD-GNN documentation site.

The Markdown pages in ``docs/`` are written to render on GitHub as well, so they embed
images that live elsewhere in the repository (``../assets/...``, ``../results/plots/...``).
MkDocs only serves files inside ``docs/``. These hooks copy exactly the images the pages
reference into the site and rewrite the links, so there is one source for every figure.
"""

from __future__ import annotations

import re
from pathlib import Path

from mkdocs.structure.files import File, Files

ROOT = Path(__file__).resolve().parents[1]
SHARED = ("assets/", "results/plots/")
LINK = re.compile(r"(\]\(|src=\")\.\./((?:assets|results/plots)/[^)\"#?\s]+)")


def _referenced(docs_dir: Path) -> set[str]:
    refs: set[str] = set()
    for page in docs_dir.rglob("*.md"):
        refs.update(m.group(2) for m in LINK.finditer(page.read_text(encoding="utf-8")))
    return refs


def on_files(files: Files, config) -> Files:
    docs_dir = Path(config["docs_dir"])
    site_dir = config["site_dir"]
    for rel in sorted(_referenced(docs_dir)):
        src = ROOT / rel
        if src.is_file() and files.get_file_from_path(rel) is None:
            files.append(File(rel, str(ROOT), site_dir, config["use_directory_urls"]))
    return files


def on_page_markdown(markdown: str, page, config, files) -> str:
    # Pages sit at the top of docs/, so "../assets/x" becomes the site-root "assets/x",
    # which MkDocs then resolves against the files added above.
    return LINK.sub(lambda m: m.group(1) + m.group(2), markdown)
