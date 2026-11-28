"""Sentence-level verifier: P(sentence is supported by its cited passage)."""
import numpy as np


class Verifier:
    """Wraps either an NLI model (uses its 'entailment' probability) or our
    fine-tuned binary model (label 1 = supported)."""

    def __init__(self, model_name, max_length=512, device=None, batch_size=8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).float().to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size
        labels = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        if "entailment" in labels:
            self.support_idx = labels["entailment"]
        elif "supported" in labels:
            self.support_idx = labels["supported"]
        elif self.model.config.num_labels == 2:
            self.support_idx = 1
        else:
            raise ValueError(f"can't tell which label means 'supported': {labels}")

    def score_pairs(self, premises, hypotheses):
        probs = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                           truncation="only_first", max_length=self.max_length,
                           padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits.float()
            probs.append(self.torch.softmax(logits, -1)[:, self.support_idx].cpu().numpy())
        return np.concatenate(probs) if probs else np.zeros(0)

    def verify(self, sentences, passages):
        return verify_sentences(self.score_pairs, sentences, passages)


def verify_sentences(score_pairs, sentences, passages):
    """Score each sentence against each cited passage (and their concatenation)
    and keep the best. Uncited sentences are checked against all passages."""
    prem, hyp, owner = [], [], []
    for si, s in enumerate(sentences):
        cited = [c for c in s["cites"] if 1 <= c <= len(passages)] or list(range(1, len(passages) + 1))
        texts = [passages[c - 1].text for c in cited]
        if len(texts) > 1:
            texts.append(" ".join(texts))
        for t in texts:
            prem.append(t)
            hyp.append(s["clean"])
            owner.append(si)
    support = [0.0] * len(sentences)
    if prem:
        for o, p in zip(owner, score_pairs(prem, hyp)):
            support[o] = max(support[o], float(p))
    return support
