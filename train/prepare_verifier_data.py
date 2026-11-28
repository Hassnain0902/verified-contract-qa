"""Turn RAGBench and RAGTruth into sentence-level (premise, hypothesis, label) pairs.

label 1 = supported, 0 = unsupported. Output: data/prepared/<source>_<domain>_<split>.jsonl

Leakage guards (spec section 2, "Data traps"):
  * RAGBench examples whose documents contain text from OUR held-out test contracts
    (data/splits.json) are dropped from every split we train on.
  * RAGBench train/dev examples sharing a document with RAGBench test are dropped.
  * Exact duplicate (question, response) pairs are dropped.

The premise is built the same way for supported and unsupported sentences (top
word-overlap document sentences, ~1500 chars), so the model can't cheat by
looking at premise length or emptiness.

Usage:
  python train/prepare_verifier_data.py ragbench            # all 12 domains
  python train/prepare_verifier_data.py ragbench --domains cuad
  python train/prepare_verifier_data.py ragtruth            # needs data/download_ragtruth.py first
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.config import add_config_args, load_config, resolve  # noqa: E402
from vcqa.generate import sentence_spans, split_sentences  # noqa: E402
from vcqa.ingest import ContractStore  # noqa: E402
from vcqa.retrieval import tokenize  # noqa: E402

RAGBENCH_DOMAINS = ["covidqa", "cuad", "delucionqa", "emanual", "expertqa", "finqa",
                    "hagrid", "hotpotqa", "msmarco", "pubmedqa", "tatqa", "techqa"]
OUT = ROOT / "data" / "prepared"


def build_premise(doc_sents, hypothesis, budget=1500):
    q = set(tokenize(hypothesis))
    ranked = sorted(range(len(doc_sents)), key=lambda i: -len(q & set(tokenize(doc_sents[i]))))
    chosen, total = [], 0
    for i in ranked:
        n = len(doc_sents[i])
        if chosen and total + n > budget:
            continue
        chosen.append(i)
        total += n
        if total >= budget:
            break
    return " ".join(doc_sents[i] for i in sorted(chosen))[: budget * 2]


def _norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _fingerprint(t):
    return hashlib.sha1(_norm(t)[:300].encode()).hexdigest()


class LeakChecker:
    """Does a document contain text from one of our held-out test contracts?"""

    def __init__(self, cfg):
        self.blob = ""
        splits = resolve(cfg["splits_file"])
        if not splits.exists():
            print("WARNING: data/splits.json missing - cannot filter test-contract leakage. "
                  "Run data/make_splits.py first.")
            return
        store = ContractStore(resolve(cfg["corpus"]["root"]))
        test = json.loads(splits.read_text())["test"]
        self.blob = "\n".join(_norm(store.get(d)) for d in test)

    def leaks(self, text):
        if not self.blob:
            return False
        n = _norm(text)
        probes = [n[i:i + 200] for i in {0, max(0, len(n) // 2 - 100), max(0, len(n) - 200)}]
        return any(len(p) >= 100 and p in self.blob for p in probes)


def write(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter(r["label"] for r in rows)
    print(f"  {name}: {len(rows)} sentences ({c[0]} unsupported, {c[1]} supported)")


def prepare_ragbench(cfg, domains):
    from datasets import load_dataset

    leak = LeakChecker(cfg)
    for domain in domains:
        ds = load_dataset("rungalileo/ragbench", domain)
        test_fps = {_fingerprint(d) for ex in ds["test"] for d in ex["documents"]}
        stats = Counter()
        for split, name in (("train", "train"), ("validation", "dev"), ("test", "test")):
            rows, seen = [], set()
            for ex in ds[split]:
                key = (ex["question"], ex["response"])
                if key in seen:
                    stats["duplicate"] += 1
                    continue
                seen.add(key)
                # only CUAD documents can contain our test contracts; skip the slow check elsewhere
                if domain == "cuad" and any(leak.leaks(d) for d in ex["documents"]):
                    stats[f"leak_test_contract_{name}"] += 1
                    continue
                if name != "test" and any(_fingerprint(d) in test_fps for d in ex["documents"]):
                    stats[f"shares_doc_with_ragbench_test_{name}"] += 1
                    continue
                if not ex.get("response_sentences"):
                    continue
                doc_sents = [s for doc in ex["documents_sentences"] for _, s in doc]
                unsupported = set(ex.get("unsupported_response_sentence_keys") or [])
                for key_, sent in ex["response_sentences"]:
                    if len(sent.strip()) < 5:
                        continue
                    rows.append({"premise": build_premise(doc_sents, sent), "hypothesis": sent,
                                 "label": 0 if key_ in unsupported else 1, "source": "ragbench",
                                 "domain": domain, "example_id": ex["id"]})
            write(rows, f"ragbench_{domain}_{name}.jsonl")
        print(f"  [{domain}] dropped: {dict(stats)}")


def prepare_ragtruth(tasks, seed=0):
    src_dir = ROOT / "data" / "ragtruth"
    sources = {}
    with open(src_dir / "source_info.jsonl", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            sources[s["source_id"]] = s
    by_split = {"train": [], "dev": [], "test": []}
    train_ids = sorted({sid for sid, s in sources.items()})
    random.Random(seed).shuffle(train_ids)
    dev_ids = set(train_ids[: len(train_ids) // 10])           # 10% of sources for dev
    with open(src_dir / "response.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            s = sources[r["source_id"]]
            if s["task_type"] not in tasks or r.get("quality") not in (None, "good"):
                continue
            info = s["source_info"]
            if s["task_type"] == "QA":
                context = info["passages"]
            elif isinstance(info, str):
                context = info
            else:
                context = json.dumps(info, ensure_ascii=False)
            doc_sents = split_sentences(context)
            spans = [(lab["start"], lab["end"]) for lab in r["labels"]]
            split = "test" if r["split"] == "test" else ("dev" if r["source_id"] in dev_ids else "train")
            text = r["response"]
            for s0, e0 in sentence_spans(text):
                sent = text[s0:e0].strip()
                if len(sent) < 5:
                    continue
                bad = any(min(e0, e) > max(s0, s) for s, e in spans)
                by_split[split].append({"premise": build_premise(doc_sents, sent), "hypothesis": sent,
                                        "label": 0 if bad else 1, "source": "ragtruth",
                                        "domain": s["task_type"].lower(), "example_id": r["id"],
                                        "generator": r["model"]})
    tag = "_".join(t.lower() for t in tasks)
    for split, rows in by_split.items():
        write(rows, f"ragtruth_{tag}_{split}.jsonl")


if __name__ == "__main__":
    ap = add_config_args(argparse.ArgumentParser())
    ap.add_argument("source", choices=["ragbench", "ragtruth"])
    ap.add_argument("--domains", nargs="+", default=RAGBENCH_DOMAINS)
    ap.add_argument("--tasks", nargs="+", default=["QA"], help="RAGTruth tasks: QA Summary Data2txt")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.source == "ragbench":
        prepare_ragbench(cfg, args.domains)
    else:
        prepare_ragtruth(args.tasks)
