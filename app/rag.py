"""The RAG pipeline: ingest -> retrieve -> generate -> extract citations."""
import re
from pathlib import Path
from typing import List, Optional

from . import config
from .ingest import build_chunks
from .llm import get_llm
from .vector_store import SentenceTransformerEmbedder, VectorStore

NOT_FOUND = "I couldn't find this in the uploaded papers."
_CITE_RE = re.compile(r"\[(\d+)\]")


def parse_citations(answer: str, n_passages: int) -> List[int]:
    """Passage numbers cited in the answer, in order of first appearance,
    ignoring numbers that don't correspond to a retrieved passage."""
    seen: List[int] = []
    for m in _CITE_RE.finditer(answer):
        n = int(m.group(1))
        if 1 <= n <= n_passages and n not in seen:
            seen.append(n)
    return seen


class RAGPipeline:
    def __init__(
        self,
        store: Optional[VectorStore] = None,
        llm=None,
        top_k: int = None,
        chunk_size: int = None,
        chunk_overlap: int = None,
        min_score: float = None,
    ):
        self.store = store or VectorStore(
            config.INDEX_DIR, SentenceTransformerEmbedder(config.EMBEDDING_MODEL)
        )
        self.llm = llm or get_llm()
        self.top_k = top_k or config.TOP_K
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP
        self.min_score = config.MIN_SCORE if min_score is None else min_score

    # ---------- ingestion ----------
    def ingest_pdf(self, path, doc_name: str = None) -> dict:
        name = doc_name or Path(path).name
        chunks = build_chunks(path, name, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise ValueError("No extractable text found (is this a scanned PDF?)")
        if self.store.has_document(name):
            self.store.remove_document(name)  # re-upload replaces the old version
        self.store.add(chunks)
        return {"document": name, "chunks": len(chunks)}

    def delete_document(self, name: str) -> bool:
        return self.store.remove_document(name)

    def list_documents(self) -> dict:
        return self.store.documents()

    # ---------- question answering ----------
    def retrieve(self, question: str, top_k: int = None, documents: List[str] = None) -> List[dict]:
        return self.store.search(question, top_k or self.top_k, documents)

    def ask(self, question: str, top_k: int = None, documents: List[str] = None) -> dict:
        hits = self.retrieve(question, top_k, documents)
        if not hits or hits[0]["score"] < self.min_score:
            return {"answer": NOT_FOUND, "citations": [], "retrieved": self._fmt(hits)}

        answer = self.llm.generate(question, hits)
        cited_ids = parse_citations(answer, len(hits))
        formatted = self._fmt(hits)
        citations = [c for c in formatted if c["id"] in cited_ids]
        citations.sort(key=lambda c: cited_ids.index(c["id"]))
        return {"answer": answer, "citations": citations, "retrieved": formatted}

    @staticmethod
    def _fmt(hits: List[dict]) -> List[dict]:
        return [
            {
                "id": i,
                "document": h["doc"],
                "page": h["page"],
                "score": round(h["score"], 4),
                "text": h["text"],
            }
            for i, h in enumerate(hits, start=1)
        ]
