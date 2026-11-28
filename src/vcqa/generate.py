"""Prompting, answer parsing, and two generator backends (Ollama / Hugging Face)."""
import re

SYSTEM_PROMPT = """You answer questions about a contract using ONLY the numbered passages you are given.
Rules:
1. End EVERY sentence with the ID(s) of the passage(s) it relies on, e.g. [P2] or [P1][P3].
2. Quote the contract's exact words in double quotes wherever you can.
3. Do not use outside knowledge or guess. If the passages do not answer the question, reply exactly: NOT_FOUND
4. At most 4 short sentences. No preamble, no legal advice."""


def format_passages(passages):
    return "\n\n".join(f"[P{i + 1}] {c.text}" for i, c in enumerate(passages))


def build_prompt(question, passages):
    return (f"Passages from the contract:\n\n{format_passages(passages)}\n\n"
            f"Question: {question}\n\n"
            "Answer (every sentence must end with its passage ID, e.g. [P1]):")


def build_retry_prompt(question, passages, previous_answer, flagged):
    bad = "\n".join(f"- {s}" for s in flagged)
    return (f"Passages from the contract:\n\n{format_passages(passages)}\n\n"
            f"Question: {question}\n\n"
            f"Your previous answer was:\n{previous_answer}\n\n"
            f"These sentences are NOT supported by the passages they cite:\n{bad}\n\n"
            "Rewrite the answer. Remove or fix those sentences so that every claim is stated directly "
            "in the cited passage, quoting it exactly. If nothing can be supported, reply exactly: NOT_FOUND\n\n"
            "Answer:")


_CITE_RE = re.compile(r"\[\s*((?:P\s*\d+\s*[,;]?\s*)+)\]", re.I)
_SPLIT_RE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z\"'(“])")


def is_not_found(text):
    return not text.strip() or "NOT_FOUND" in text.upper().replace(" ", "_")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SPLIT_RE.split(text) if s.strip()]


def sentence_spans(text):
    """(start, end) char offsets of sentences in the ORIGINAL text."""
    spans, start = [], 0
    for m in _SPLIT_RE.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def parse_answer(text, n_passages):
    """-> [{"text": with citations, "clean": without, "cites": [1-based passage ids]}]"""
    out = []
    for sent in split_sentences(text):
        cites = []
        for group in _CITE_RE.findall(sent):
            for num in re.findall(r"\d+", group):
                n = int(num)
                if 1 <= n <= n_passages and n not in cites:
                    cites.append(n)
        clean = re.sub(r"\s+([.,;!?])", r"\1", _CITE_RE.sub("", sent)).strip()
        if len(re.findall(r"[A-Za-z]", clean)) >= 3:      # skip leftover fragments like "[P1]."
            out.append({"text": sent, "clean": clean, "cites": cites})
    return out


class OllamaGenerator:
    def __init__(self, model, url="http://localhost:11434", num_ctx=8192, temperature=0.0,
                 max_new_tokens=300, timeout=600):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout
        self.options = {"num_ctx": num_ctx, "temperature": temperature, "num_predict": max_new_tokens}

    def __call__(self, system, prompt):
        import requests

        r = requests.post(f"{self.url}/api/chat", timeout=self.timeout, json={
            "model": self.model, "stream": False, "options": self.options,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        })
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class HFGenerator:
    """For Kaggle/Colab GPUs: any chat model on the Hugging Face Hub."""

    def __init__(self, model, temperature=0.0, max_new_tokens=300, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto")
        self.temperature, self.max_new_tokens = temperature, max_new_tokens

    def __call__(self, system, prompt):
        import torch

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(self.model.device)
        kw = {"do_sample": False} if self.temperature <= 0 else {"do_sample": True, "temperature": self.temperature}
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def make_generator(cfg):
    g = cfg["generator"]
    if g["backend"] == "ollama":
        return OllamaGenerator(g["model"], g["ollama_url"], g["num_ctx"], g["temperature"], g["max_new_tokens"])
    if g["backend"] == "hf":
        return HFGenerator(g["model"], g["temperature"], g["max_new_tokens"])
    raise ValueError(f"unknown generator backend {g['backend']}")
