"""BM25 + embedding search over ONE contract, merged with reciprocal rank fusion.

Contracts are small (at most a few hundred chunks), so a plain numpy dot product
is all the "vector store" we need; embeddings are cached on disk per contract.
"""
import hashlib
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import chunk_text

_STOP = set("a an the of to and or in on for by with is are be as at this that "
            "any such shall may from its it which".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def rrf(rankings, k=60):
    """Reciprocal rank fusion. `rankings` are lists of item ids, best first."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: -scores[i]), scores


class Embedder:
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name, cache_dir=None, device=None):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.cache_dir = Path(cache_dir) / "emb" if cache_dir else None
        self.prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() and "-en" in model_name.lower() else ""

    def encode_passages(self, texts):
        path = None
        if self.cache_dir:
            key = hashlib.sha1((self.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()
            path = self.cache_dir / f"{key}.npy"
            if path.exists():
                return np.load(path)
        emb = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                show_progress_bar=False).astype(np.float32)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        return emb

    def encode_query(self, query):
        return self.model.encode([self.prefix + query], normalize_embeddings=True,
                                 show_progress_bar=False)[0].astype(np.float32)


class _ContractIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])
        self.emb = None


class HybridRetriever:
    def __init__(self, cfg, embedder=None):
        self.cfg = cfg
        self.embedder = embedder
        self._indexes = {}

    def index(self, doc_id, text):
        if doc_id not in self._indexes:
            ch = self.cfg["chunking"]
            self._indexes[doc_id] = _ContractIndex(chunk_text(text, doc_id, ch["size_chars"], ch["overlap_chars"]))
        return self._indexes[doc_id]

    def search(self, doc_id, text, query, mode=None, k=None):
        """Return [(Chunk, fused_score)] best first, scoped to this contract."""
        r = self.cfg["retrieval"]
        mode = mode or r["mode"]
        idx = self.index(doc_id, text)
        rankings = []
        if mode in ("bm25", "hybrid"):
            s = idx.bm25.get_scores(tokenize(query))
            rankings.append([int(i) for i in np.argsort(-s)[: r["bm25_k"]]])
        if mode in ("dense", "hybrid"):
            if self.embedder is None:
                if mode == "dense":
                    raise ValueError("dense retrieval needs an embedder")
            else:
                if idx.emb is None:
                    idx.emb = self.embedder.encode_passages([c.text for c in idx.chunks])
                s = idx.emb @ self.embedder.encode_query(query)
                rankings.append([int(i) for i in np.argsort(-s)[: r["dense_k"]]])
        order, scores = rrf(rankings, r["rrf_k"])
        return [(idx.chunks[i], scores[i]) for i in order[: k or r["fused_k"]]]
