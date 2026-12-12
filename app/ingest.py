"""PDF text extraction and sentence-aware chunking.

Chunking is done per page so every chunk maps to exactly one page number,
which is what makes page-level citations possible.
"""
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join hyphenated line breaks
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Split text into ~chunk_size-character chunks on sentence boundaries,
    carrying up to `overlap` characters of trailing sentences into the next chunk."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = clean_text(text)
    if not text:
        return []

    sentences: List[str] = []
    for sent in _SENT_SPLIT.split(text):
        while len(sent) > chunk_size:  # pathological long "sentence" (tables, refs)
            sentences.append(sent[:chunk_size])
            sent = sent[chunk_size:]
        if sent:
            sentences.append(sent)

    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for sent in sentences:
        if cur and cur_len + len(sent) + 1 > chunk_size:
            chunks.append(" ".join(cur))
            keep: List[str] = []
            kept_len = 0
            for prev in reversed(cur):
                if kept_len + len(prev) + 1 > overlap:
                    break
                keep.insert(0, prev)
                kept_len += len(prev) + 1
            cur, cur_len = keep, kept_len
        cur.append(sent)
        cur_len += len(sent) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def extract_pages(pdf_path) -> List[Tuple[int, str]]:
    """Return [(page_number starting at 1, text), ...] for pages with text."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


def build_chunks(
    pdf_path, doc_name: str = None, chunk_size: int = 800, overlap: int = 150
) -> List[Chunk]:
    doc_name = doc_name or Path(pdf_path).name
    chunks: List[Chunk] = []
    for page_no, text in extract_pages(pdf_path):
        for n, piece in enumerate(chunk_text(text, chunk_size, overlap)):
            chunks.append(
                Chunk(chunk_id=f"{doc_name}::p{page_no}::c{n}", doc=doc_name, page=page_no, text=piece)
            )
    return chunks
