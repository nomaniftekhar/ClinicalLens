"""Document loading and chunking."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int | None
    text: str


def read_document(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text). Page is None for plain text."""
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
        return pages
    if ext in {".txt", ".md"}:
        return [(None, data.decode("utf-8", errors="ignore"))]
    return []


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph/sentence-aware splitter with character overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        pieces = re.split(r"(?<=[.!?])\s+", para) if len(para) > size else [para]
        for piece in pieces:
            if buf and len(buf) + len(piece) + 1 > size:
                chunks.append(buf.strip())
                tail = buf[-overlap:] if overlap else ""
                buf = tail[tail.find(" ") + 1 :] if " " in tail else tail
            buf = f"{buf}\n{piece}" if buf else piece
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def build_chunks(
    docs: list[tuple[str, bytes]], size: int, overlap: int
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for name, data in docs:
        for page, text in read_document(name, data):
            for piece in split_text(clean_text(text), size, overlap):
                chunks.append(Chunk(len(chunks), name, page, piece))
    return chunks


def load_directory(directory: Path) -> list[tuple[str, bytes]]:
    docs = []
    if directory.exists():
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                docs.append((path.name, path.read_bytes()))
    return docs
