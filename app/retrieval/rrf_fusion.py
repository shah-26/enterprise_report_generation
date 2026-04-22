# app/retrieval/rrf_fusion.py
# RRF formula: score(d, q) = Σ 1 / (k + rank(d, q))
# k=60 is standard; produces stable scores regardless of raw score distributions.

def reciprocal_rank_fusion(
    dense_results:  list[dict],
    sparse_results: list[dict],
    k: int = 60,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> list[dict]:

    scores: dict[str, float] = {}
    meta:   dict[str, dict] = {}

    for rank, doc in enumerate(dense_results):
        cid = doc["chunk_id"]
        scores[cid] = scores.get(cid, 0) + dense_weight * (1 / (k + rank + 1))
        meta[cid] = doc

    for rank, doc in enumerate(sparse_results):
        cid = doc["chunk_id"]
        scores[cid] = scores.get(cid, 0) + sparse_weight * (1 / (k + rank + 1))
        meta.setdefault(cid, doc)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{**meta[cid], "fused_score": score} for cid, score in ranked]
