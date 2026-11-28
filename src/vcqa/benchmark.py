"""LegalBench-RAG loading helpers."""
import json

from .config import resolve


def load_benchmark(path, docs=None):
    """-> [{qid, query, doc_id, gold: [(start, end)], answers: [str]}].
    Keeps queries whose gold snippets are all in one contract (true for CUAD)."""
    data = json.loads(resolve(path).read_text(encoding="utf-8"))
    tests = data["tests"] if isinstance(data, dict) else data
    out = []
    for i, t in enumerate(tests):
        files = {s["file_path"] for s in t["snippets"]}
        if len(files) != 1:
            continue
        doc = files.pop()
        if docs is not None and doc not in docs:
            continue
        out.append({"qid": i, "query": t["query"], "doc_id": doc,
                    "gold": [tuple(s["span"]) for s in t["snippets"]],
                    "answers": [s.get("answer", "") for s in t["snippets"]]})
    return out


def split_docs(cfg, split):
    """Set of doc_ids in a split ("test"/"train"), or None for "all"."""
    if split == "all":
        return None
    p = resolve(cfg["splits_file"])
    if not p.exists():
        raise SystemExit("data/splits.json not found - run: python data/make_splits.py")
    return set(json.loads(p.read_text())[split])
