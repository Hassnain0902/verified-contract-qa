"""Retrieval ablation on the CUAD part of LegalBench-RAG: char-level Precision@k / Recall@k.

Note: retrieval is scoped to the gold contract (the user picks a contract in our app),
which is easier than LegalBench-RAG's original whole-corpus setting. Say so when reporting.

  python eval/eval_retrieval.py --modes bm25 dense hybrid hybrid+rerank --ks 1 2 4 8 --limit 300
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.benchmark import load_benchmark, split_docs  # noqa: E402
from vcqa.config import add_config_args, load_config, resolve  # noqa: E402
from vcqa.ingest import ContractStore  # noqa: E402
from vcqa.metrics import bootstrap_ci, char_precision_recall, snippet_hit_recall  # noqa: E402
from vcqa.retrieval import Embedder, HybridRetriever  # noqa: E402


def main():
    ap = add_config_args(argparse.ArgumentParser())
    ap.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid", "hybrid+rerank"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    store = ContractStore(resolve(cfg["corpus"]["root"]), cfg["corpus"]["pattern"])
    queries = load_benchmark(cfg["benchmark_file"], split_docs(cfg, args.split))
    if args.limit:
        queries = queries[: args.limit]
    print(f"{len(queries)} queries")

    needs_dense = any(m.split("+")[0] in ("dense", "hybrid") for m in args.modes)
    embedder = Embedder(cfg["retrieval"]["embed_model"], resolve(cfg["cache_dir"])) if needs_dense else None
    reranker = None
    if any(m.endswith("+rerank") for m in args.modes):
        from vcqa.rerank import Reranker
        reranker = Reranker(cfg["rerank"]["model"])
    retriever = HybridRetriever(cfg, embedder)
    kmax = max(args.ks)

    rows = []
    for qi, q in enumerate(queries):
        text = store.get(q["doc_id"])
        for mode in args.modes:
            base, _, rr = mode.partition("+")
            cands = retriever.search(q["doc_id"], text, q["query"], mode=base, k=max(kmax, cfg["retrieval"]["fused_k"]))
            ranked = reranker.rerank(q["query"], cands, kmax) if rr else cands[:kmax]
            for k in args.ks:
                spans = [(c.start, c.end) for c, _ in ranked[:k]]
                p, r = char_precision_recall(spans, q["gold"])
                rows.append({"qid": q["qid"], "mode": mode, "k": k, "precision": p, "recall": r,
                             "hit_recall": snippet_hit_recall(spans, q["gold"])})
        if (qi + 1) % 25 == 0:
            print(f"  {qi + 1}/{len(queries)}")

    out_dir = resolve("reports")
    out_dir.mkdir(exist_ok=True)
    tag = time.strftime("%Y%m%d-%H%M")
    with open(out_dir / f"retrieval_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# Retrieval: LegalBench-RAG CUAD ({args.split} contracts, n={len(queries)}, contract-scoped)\n",
             "| mode | k | Precision@k (char) | Recall@k (char) | Snippet hit recall@k |", "|---|---|---|---|---|"]
    mean = lambda a: float(np.mean(a))  # noqa: E731
    for mode in args.modes:
        for k in args.ks:
            sub = [r for r in rows if r["mode"] == mode and r["k"] == k]
            cells = []
            for key in ("precision", "recall", "hit_recall"):
                v = np.array([r[key] for r in sub])
                lo, hi = bootstrap_ci(mean, v)
                cells.append(f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]")
            lines.append(f"| {mode} | {k} | " + " | ".join(cells) + " |")
    lines.append("\nBrackets: 95% bootstrap interval over queries.")
    (out_dir / f"retrieval_{tag}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
