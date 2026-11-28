"""End-to-end: retrieve -> re-rank -> generate -> verify -> answer / regenerate / abstain."""
import time
from contextlib import contextmanager

from .generate import SYSTEM_PROMPT, build_prompt, build_retry_prompt, is_not_found, parse_answer

ABSTAIN_MESSAGE = "I can't find support for this in the contract."


def all_supported(sentences, threshold):
    return bool(sentences) and all(s["support"] is not None and s["support"] >= threshold for s in sentences)


def confidence(sentences):
    """Answer-level confidence = weakest sentence's support (used for risk-coverage)."""
    vals = [s["support"] for s in sentences if s["support"] is not None]
    return min(vals) if vals else 0.0


def redecide(result, threshold):
    """Re-apply a new threshold to stored scores without calling any model
    (used by the UI slider). Regeneration is not re-run."""
    for attempt in result["attempts"]:
        if attempt["sentences"] and all_supported(attempt["sentences"], threshold):
            return {**result, "status": "answered", "sentences": _mark(attempt["sentences"], threshold),
                    "reason": None, "threshold": threshold}
    last = result["attempts"][-1]["sentences"] if result["attempts"] else []
    return {**result, "status": "abstained", "sentences": _mark(last, threshold),
            "reason": result.get("reason") or "unsupported", "threshold": threshold}


def _mark(sentences, threshold):
    return [{**s, "supported": None if s["support"] is None else s["support"] >= threshold} for s in sentences]


class Pipeline:
    def __init__(self, cfg, store, retriever, generator, reranker=None, verifier=None):
        self.cfg, self.store, self.retriever = cfg, store, retriever
        self.generator, self.reranker, self.verifier = generator, reranker, verifier

    @classmethod
    def from_config(cls, cfg, with_generator=True):
        from .config import resolve
        from .generate import make_generator
        from .ingest import open_store
        from .retrieval import Embedder, HybridRetriever

        embedder = None
        if cfg["retrieval"]["mode"] in ("dense", "hybrid"):
            embedder = Embedder(cfg["retrieval"]["embed_model"], resolve(cfg["cache_dir"]))
        reranker = verifier = None
        if cfg["rerank"]["enabled"]:
            from .rerank import Reranker
            reranker = Reranker(cfg["rerank"]["model"])
        if cfg["verifier"]["enabled"]:
            from .verify import Verifier
            v = cfg["verifier"]["model"]
            verifier = Verifier(str(resolve(v)) if resolve(v).exists() else v, cfg["verifier"]["max_length"])
        return cls(cfg, open_store(cfg), HybridRetriever(cfg, embedder),
                   make_generator(cfg) if with_generator else None, reranker, verifier)

    # ---- stages ---------------------------------------------------------
    def retrieve(self, doc_id, question, mode=None, use_rerank=True):
        text = self.store.get(doc_id)
        cands = self.retriever.search(doc_id, text, question, mode=mode)
        top_n = self.cfg["rerank"]["top_n"]
        if self.reranker is not None and use_rerank:
            return [c for c, _ in self.reranker.rerank(question, cands, top_n)]
        return [c for c, _ in cands[:top_n]]

    @contextmanager
    def _timed(self, timings, name):
        t0 = time.perf_counter()
        yield
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - t0

    def _verify(self, sentences, passages):
        for s, sup in zip(sentences, self.verifier.verify(sentences, passages)):
            s["support"] = sup

    def answer(self, doc_id, question, use_verifier=True, threshold=None, regenerate=None):
        threshold = self.cfg["verifier"]["threshold"] if threshold is None else threshold
        regenerate = self.cfg["pipeline"]["regenerate"] if regenerate is None else regenerate
        t = {}
        with self._timed(t, "retrieve"):
            passages = self.retrieve(doc_id, question)
        result = {"doc_id": doc_id, "question": question, "threshold": threshold, "attempts": [], "timings": t,
                  "passages": [{"pid": i + 1, "chunk_id": c.chunk_id, "start": c.start, "end": c.end,
                                "text": c.text} for i, c in enumerate(passages)],
                  "regenerated": False, "reason": None}

        with self._timed(t, "generate"):
            raw = self.generator(SYSTEM_PROMPT, build_prompt(question, passages))
        sents = parse_answer(raw, len(passages))
        for s in sents:
            s["support"] = None
        result["attempts"].append({"raw": raw, "sentences": sents})
        if is_not_found(raw) or not sents:
            return self._finish(result, "abstained", [], "no_answer_in_passages")
        if not use_verifier or self.verifier is None:
            return self._finish(result, "unverified", sents, None)

        with self._timed(t, "verify"):
            self._verify(sents, passages)
        flagged = [s["clean"] for s in sents if s["support"] < threshold]
        if flagged and regenerate:
            result["regenerated"] = True
            with self._timed(t, "regenerate"):
                raw2 = self.generator(SYSTEM_PROMPT, build_retry_prompt(question, passages, raw, flagged))
            sents2 = parse_answer(raw2, len(passages))
            result["attempts"].append({"raw": raw2, "sentences": sents2})
            if is_not_found(raw2) or not sents2:
                return self._finish(result, "abstained", _mark(sents, threshold), "gave_up_after_retry")
            with self._timed(t, "verify"):
                self._verify(sents2, passages)
            sents = sents2
        if all_supported(sents, threshold):
            return self._finish(result, "answered", _mark(sents, threshold), None)
        return self._finish(result, "abstained", _mark(sents, threshold), "unsupported_after_retry")

    @staticmethod
    def _finish(result, status, sentences, reason):
        result.update(status=status, sentences=sentences, reason=reason,
                      confidence=confidence(result["attempts"][0]["sentences"]))
        return result
