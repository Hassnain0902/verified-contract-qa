"""Prompting, answer parsing, and generator backends (Ollama / cloud API / Hugging Face)."""
import os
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
    def __init__(self, model, url="http://localhost:11434", num_ctx=4096, temperature=0.0,
                 max_new_tokens=200, keep_alive="30m", timeout=600):
        self.model, self.url, self.timeout, self.keep_alive = model, url.rstrip("/"), timeout, keep_alive
        self.options = {"num_ctx": num_ctx, "temperature": temperature, "num_predict": max_new_tokens}

    def __call__(self, system, prompt):
        import requests

        r = requests.post(f"{self.url}/api/chat", timeout=self.timeout, json={
            "model": self.model, "stream": False, "options": self.options, "keep_alive": self.keep_alive,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        })
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class CloudGenerator:
    """Any OpenAI-compatible chat API (default: Groq's free tier). Key comes from an env var / .env file.

    Hosted model lists change often, so if the configured model isn't offered any more we ask the
    API which models exist and pick the best available one (see PREFERRED)."""

    PREFERRED = ["llama-3.3-70b", "gpt-oss-120b", "llama-4-maverick", "llama-4-scout", "qwen3", "kimi-k2",
                 "gpt-oss-20b", "llama-3.1-8b"]
    NOT_CHAT = ("whisper", "tts", "guard", "embed", "playai", "orpheus", "compound", "safeguard")

    def __init__(self, base_url, model, api_key_env="GROQ_API_KEY", temperature=0.0, max_new_tokens=200, timeout=60):
        self.key = os.environ.get(api_key_env)
        if not self.key:
            raise RuntimeError(f"No API key: put {api_key_env}=your_key in a .env file in the project folder "
                               "(free key at https://console.groq.com/keys), then restart the app.")
        self.base = base_url.rstrip("/")
        self.url, self.timeout = self.base + "/chat/completions", timeout
        self.temperature, self.max_new_tokens = temperature, max_new_tokens
        self.model = self.pick_model(model)
        print(f"Cloud model: {self.model}")

    def available_models(self):
        import requests

        r = requests.get(self.base + "/models", headers={"Authorization": f"Bearer {self.key}"}, timeout=self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Cloud API error {r.status_code}: {r.text[:300]}")
        return [m["id"] for m in r.json().get("data", []) if m.get("active", True)]

    def pick_model(self, wanted):
        try:
            ids = self.available_models()
        except Exception:  # noqa: BLE001 - if listing fails, just try the configured name
            return wanted
        if wanted in ids:
            return wanted
        chat = [i for i in ids if not any(w in i.lower() for w in self.NOT_CHAT)]
        for pref in self.PREFERRED:
            for i in chat:
                if pref in i.lower():
                    return i
        if chat:
            return chat[0]
        raise RuntimeError(f"No chat model available from {self.base}. Models listed: {ids[:20]}")

    def __call__(self, system, prompt):
        import requests

        body = {"model": self.model, "temperature": self.temperature,
                # cloud tokens are cheap; reasoning models also spend tokens thinking before answering
                "max_tokens": max(self.max_new_tokens, 1024),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
        r = requests.post(self.url, timeout=self.timeout, headers={"Authorization": f"Bearer {self.key}"}, json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"Cloud API error {r.status_code} (model {self.model}): {r.text[:300]}")
        msg = r.json()["choices"][0]["message"]
        text = msg.get("content") or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # drop reasoning blocks if any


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


def make_generator(cfg, backend=None):
    g = cfg["generator"]
    backend = backend or g["backend"]
    if backend == "ollama":
        return OllamaGenerator(g["model"], g["ollama_url"], g["num_ctx"], g["temperature"], g["max_new_tokens"],
                               g.get("keep_alive", "30m"))
    if backend == "cloud":
        c = cfg["cloud"]
        return CloudGenerator(c["base_url"], c["model"], c["api_key_env"], g["temperature"], g["max_new_tokens"])
    if backend == "hf":
        return HFGenerator(g["model"], g["temperature"], g["max_new_tokens"])
    raise ValueError(f"unknown generator backend {backend}")
