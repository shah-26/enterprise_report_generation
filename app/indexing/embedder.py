# app/indexing/embedder.py
from openai import OpenAI
import numpy as np

client = OpenAI()


class Embedder:
    MODEL = "text-embedding-3-small"   # 1536 dims, cheap, fast

    def embed(self, texts: list[str]) -> np.ndarray:
        # Batch in groups of 100 to respect rate limits
        all_vecs = []
        for i in range(0, len(texts), 100):
            batch = texts[i:i+100]
            resp = client.embeddings.create(model=self.MODEL, input=batch)
            vecs = [r.embedding for r in resp.data]
            all_vecs.extend(vecs)
        return np.array(all_vecs, dtype=np.float32)
