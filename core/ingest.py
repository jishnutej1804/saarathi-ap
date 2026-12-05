"""Document loading + section-aware chunking with provenance metadata.

Trusted documents may start with a metadata header (Title/Domain/Department/Source/Effective-Date)
terminated by a line '---'. Sections start with '## '. Every chunk keeps its doc, section, page
and effective date so answers can cite exactly where a fact came from.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

from pypdf import PdfReader

try:  # LangChain splitter when available (requirements.txt), pure-python fallback otherwise
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:  # pragma: no cover
    RecursiveCharacterTextSplitter = None

import config

META_KEYS = {"title", "domain", "department", "source", "effective-date", "language"}


@dataclass
class Chunk:
    chunk_id: str
    text: str
    doc: str
    title: str
    domain: str
    section: str
    source: str = ""
    department: str = ""
    effective_date: str = ""
    page: int | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def read_document(path: Path) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text). TXT/MD files are a single 'page'."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    return [(None, path.read_text(encoding="utf-8", errors="ignore"))]


def parse_header(text: str) -> tuple[dict, str]:
    """Split an optional 'Key: value' header (ending with ---) from the body."""
    meta: dict[str, str] = {}
    if "\n---" in text[:2000]:
        head, body = text.split("\n---", 1)
        for line in head.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() in META_KEYS:
                    meta[k.strip().lower()] = v.strip()
        if meta:
            return meta, body
    return meta, text


def _split(text: str, size: int, overlap: int) -> list[str]:
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""])
        return [c.strip() for c in splitter.split_text(text) if c.strip()]
    # Fallback: greedy line packing with overlap (keeps sentences intact)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    chunks, cur = [], ""
    for line in lines:
        if cur and len(cur) + len(line) + 1 > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            cur = tail[tail.find(" ") + 1:] + "\n" + line if overlap else line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks


def reflow(text: str) -> str:
    """PDF extraction inserts hard line-wraps mid-sentence; join them, but keep headings, lists and steps."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        starts_block = not line or line.startswith(("## ", "- ", "Step ")) or re.match(r"\d+\. ", line)
        prev_open = out and out[-1] and not out[-1].startswith("## ") and not out[-1].endswith((".", ":", "!", "?", ";"))
        if prev_open and not starts_block:
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out)


def chunk_document(path: Path, domain: str | None = None,
                   size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    path = Path(path)
    pages = read_document(path)
    full = "\n".join(t for _, t in pages)
    meta, _ = parse_header(full)
    dom = (domain or meta.get("domain") or path.parent.name).lower()
    if dom not in config.DOMAINS:
        dom = "governance"
    title = meta.get("title") or path.stem.replace("_", " ").title()

    chunks: list[Chunk] = []
    for page_no, page_text in pages:
        _, body = parse_header(page_text)
        if path.suffix.lower() == ".pdf":
            body = reflow(body)
        # section-aware: split on markdown-style headings
        parts = re.split(r"\n(?=## )", "\n" + body)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            section = "General"
            if part.startswith("## "):
                first, _, rest = part.partition("\n")
                section, part = first[3:].strip(), rest.strip()
            for piece in _split(part, size, overlap):
                cid = hashlib.md5(f"{path.name}|{page_no}|{section}|{piece}".encode()).hexdigest()[:12]
                chunks.append(Chunk(
                    chunk_id=cid, text=piece, doc=path.name, title=title, domain=dom, section=section,
                    source=meta.get("source", "User-uploaded document"),
                    department=meta.get("department", ""),
                    effective_date=meta.get("effective-date", ""), page=page_no))
    return chunks


def load_corpus(data_dir: Path = config.DATA_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for dom in config.DOMAINS:
        for sub in [data_dir / dom, data_dir / "uploads" / dom]:
            if sub.exists():
                for p in sorted(sub.iterdir()):
                    if p.suffix.lower() in {".txt", ".md", ".pdf"}:
                        chunks.extend(chunk_document(p, dom))
    return chunks
