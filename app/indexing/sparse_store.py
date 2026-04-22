# app/indexing/sparse_store.py
from rank_bm25 import BM25Okapi
import re


class SparseStore:
    def __init__(self):
        self.bm25:    BM25Okapi | None = None
        self.chunks:  list[dict] = []

    def build(self, chunks: list):
        self.chunks = [
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id,
             "section": c.section, "page_start": c.page_start, "text": c.text}
            for c in chunks
        ]
        tokenised = [self._tokenise(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenised)

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        tokens = self._tokenise(query)
        scores = self.bm25.get_scores(tokens)
        top = sorted(enumerate(scores),
                     key=lambda x: x[1], reverse=True)[:top_k]
        return [{**self.chunks[i], "sparse_score": float(s)} for i, s in top if s > 0]

    def _tokenise(self, text: str) -> list[str]:
        return re.findall(r'\b\w+\b', text.lower())
