# app/indexing/dense_store.py
import faiss
import pickle
import numpy as np
from pathlib import Path


class DenseStore:
    def __init__(self, dim: int = 1536, index_path: str = "data/faiss.index"):
        self.dim = dim
        self.index_path = Path(index_path)
        self.meta_path = self.index_path.with_suffix(".pkl")
        # inner product → cosine after L2 norm
        self.index = faiss.IndexFlatIP(dim)
        # faiss int id → chunk metadata
        self.id_to_chunk: dict[int, dict] = {}

    def add(self, chunks: list, embeddings: np.ndarray):
        # L2-normalise for cosine similarity via inner product
        faiss.normalize_L2(embeddings)
        start = self.index.ntotal
        self.index.add(embeddings)
        for i, chunk in enumerate(chunks):
            self.id_to_chunk[start + i] = {
                "chunk_id": chunk.chunk_id,
                "doc_id":   chunk.doc_id,
                "section":  chunk.section,
                "page_start": chunk.page_start,
                "text":     chunk.text,
            }

    def search(self, query_vec: np.ndarray, top_k: int = 20) -> list[dict]:
        faiss.normalize_L2(query_vec)
        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                {**self.id_to_chunk[idx], "dense_score": float(score)})
        return results

    def save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.id_to_chunk, f)

    def load(self):
        self.index = faiss.read_index(str(self.index_path))
        with open(self.meta_path, "rb") as f:
            self.id_to_chunk = pickle.load(f)
