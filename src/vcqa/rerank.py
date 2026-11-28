"""Cross-encoder re-ranking of the fused candidates."""
import numpy as np


class Reranker:
    def __init__(self, model_name, max_length=512, device=None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length, device=device)

    def rerank(self, query, items, top_n):
        """items: [(Chunk, score)] -> top_n [(Chunk, rerank_score)]."""
        if not items:
            return []
        scores = np.asarray(self.model.predict([(query, c.text) for c, _ in items],
                                               batch_size=8, show_progress_bar=False))
        order = np.argsort(-scores)[:top_n]
        return [(items[i][0], float(scores[i])) for i in order]
