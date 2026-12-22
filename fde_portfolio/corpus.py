"""Load markdown documents and split them into citable chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = ROOT / "sample_docs"


@dataclass
class Chunk:
    doc: str          # file name, e.g. "billing_api.md"
    heading: str      # nearest markdown heading
    index: int        # position within the document
    text: str

    def label(self) -> str:
        return f"{self.doc} :: {self.heading}"


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) sections."""
    sections: list[tuple[str, str]] = []
    heading = "Introduction"
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s+(.*)$", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading = m.group(1).strip()
            buf = []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections or [("Introduction", text.strip())]


def _window(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut > start + max_chars // 2:
                end = cut
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]


def load_docs(docs_dir: str | Path | None = None, max_chars: int = 700,
              overlap: int = 80) -> list[Chunk]:
    """Chunk every .md / .txt file under docs_dir (sorted for determinism)."""
    base = Path(docs_dir) if docs_dir else DEFAULT_DOCS
    chunks: list[Chunk] = []
    files = sorted([p for p in base.glob("**/*") if p.suffix.lower() in (".md", ".txt")])
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        idx = 0
        for heading, body in _split_sections(text):
            for piece in _window(body, max_chars, overlap):
                chunks.append(Chunk(doc=p.name, heading=heading, index=idx, text=piece))
                idx += 1
    return chunks
