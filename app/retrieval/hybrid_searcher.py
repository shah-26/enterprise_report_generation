# app/retrieval/hybrid_searcher.py
import asyncio
import numpy as np
from app.indexing.embedder import Embedder
from app.indexing.dense_store import DenseStore
from app.indexing.sparse_store import SparseStore
from app.retrieval.query_rewriter import QueryRewriter
from app.retrieval.rrf_fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker


class HybridSearcher:
    def __init__(self, dense: DenseStore, sparse: SparseStore):
        self.dense = dense
        self.sparse = sparse
        self.embedder = Embedder()
        self.rewriter = QueryRewriter()
        self.reranker = Reranker()

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        queries = self.rewriter.rewrite(question)

        all_dense, all_sparse = [], []
        for q in queries:
            qvec = self.embedder.embed([q])
            all_dense.extend(self.dense.search(qvec, top_k=20))
            all_sparse.extend(self.sparse.search(q, top_k=20))

        # Deduplicate by chunk_id (keep highest score seen)
        dense_dedup = self._dedup(all_dense,  "dense_score")
        sparse_dedup = self._dedup(all_sparse, "sparse_score")

        fused = reciprocal_rank_fusion(dense_dedup, sparse_dedup)
        reranked = self.reranker.rerank(question, fused[:25], top_k=top_k)
        return reranked

    def _dedup(self, results: list[dict], score_key: str) -> list[dict]:
        seen: dict[str, dict] = {}
        for r in results:
            cid = r["chunk_id"]
            if cid not in seen or r[score_key] > seen[cid][score_key]:
                seen[cid] = r
        return sorted(seen.values(), key=lambda x: x[score_key], reverse=True)
