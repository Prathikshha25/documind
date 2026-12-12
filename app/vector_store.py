"""FAISS-backed vector store with JSON metadata sidecar.

Vectors are L2-normalised, so inner product == cosine similarity.
"""
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: List[str]):
        import numpy as np

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return np.asarray(vecs, dtype="float32")


class VectorStore:
    INDEX_FILE = "faiss.index"
    META_FILE = "meta.json"

    def __init__(self, index_dir, embedder):
        self.index_dir = Path(index_dir)
        self.embedder = embedder
        self.index = None
        self.chunks: List[dict] = []
        self._load()

    # ---------- persistence ----------
    def _load(self):
        import faiss

        idx_path = self.index_dir / self.INDEX_FILE
        meta_path = self.index_dir / self.META_FILE
        if idx_path.exists() and meta_path.exists():
            self.index = faiss.read_index(str(idx_path))
            self.chunks = json.loads(meta_path.read_text(encoding="utf-8"))

    def _save(self):
        import faiss

        self.index_dir.mkdir(parents=True, exist_ok=True)
        idx_path = self.index_dir / self.INDEX_FILE
        meta_path = self.index_dir / self.META_FILE
        if self.index is None or self.index.ntotal == 0:
            idx_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return
        faiss.write_index(self.index, str(idx_path))
        meta_path.write_text(json.dumps(self.chunks), encoding="utf-8")

    # ---------- mutation ----------
    def add(self, chunks) -> None:
        import faiss

        if not chunks:
            return
        vecs = self.embedder.encode([c.text for c in chunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.chunks.extend(c.to_dict() for c in chunks)
        self._save()

    def remove_document(self, name: str) -> bool:
        import faiss

        keep = [i for i, c in enumerate(self.chunks) if c["doc"] != name]
        if len(keep) == len(self.chunks):
            return False
        if keep:
            all_vecs = self.index.reconstruct_n(0, self.index.ntotal)
            new_index = faiss.IndexFlatIP(all_vecs.shape[1])
            new_index.add(all_vecs[keep])
            self.index = new_index
            self.chunks = [self.chunks[i] for i in keep]
        else:
            self.index, self.chunks = None, []
        self._save()
        return True

    # ---------- query ----------
    def search(self, query: str, k: int = 5, documents: Optional[List[str]] = None) -> List[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self.embedder.encode([query])
        # over-fetch when filtering by document, then trim
        fetch = self.index.ntotal if documents else min(k, self.index.ntotal)
        scores, idxs = self.index.search(q, fetch)
        hits = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            chunk = self.chunks[i]
            if documents and chunk["doc"] not in documents:
                continue
            hits.append({**chunk, "score": float(score)})
            if len(hits) == k:
                break
        return hits

    def documents(self) -> Dict[str, int]:
        return dict(Counter(c["doc"] for c in self.chunks))

    def has_document(self, name: str) -> bool:
        return any(c["doc"] == name for c in self.chunks)
