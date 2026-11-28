"""Run the full pipeline on LegalBench-RAG CUAD queries from TEST contracts.

Each line of the output keeps the first (unverified) answer AND the final verified
decision, so "verifier off vs on" comes from the same run. Resumable.

  python eval/run_batch.py --n 200 --tag qwen3b
  python eval/run_batch.py --n 200 --tag qwen7b --set generator.model=qwen2.5:7b
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.benchmark import load_benchmark, split_docs  # noqa: E402
from vcqa.config import add_config_args, load_config, resolve  # noqa: E402
from vcqa.pipeline import Pipeline  # noqa: E402


def cited_hits_gold(sentences, passages, gold):
    pids = {c for s in sentences for c in s["cites"]}
    spans = [(p["start"], p["end"]) for p in passages if p["pid"] in pids]
    return any(min(e, ge) > max(s, gs) for s, e in spans for gs, ge in gold) if spans else False


def main():
    ap = add_config_args(argparse.ArgumentParser())
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    queries = load_benchmark(cfg["benchmark_file"], split_docs(cfg, "test"))
    random.Random(args.seed).shuffle(queries)
    queries = queries[: args.n]
    out = resolve("reports/runs") / f"{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["qid"] for line in open(out)} if out.exists() else set()
    (out.parent / f"{args.tag}.config.json").write_text(json.dumps(cfg, indent=1))

    pipe = Pipeline.from_config(cfg)
    with open(out, "a", encoding="utf-8") as f:
        for i, q in enumerate(queries):
            if q["qid"] in done:
                continue
            r = pipe.answer(q["doc_id"], q["query"])
            r.update(qid=q["qid"], gold=q["gold"], gold_answers=q["answers"],
                     citation_hit_first=cited_hits_gold(r["attempts"][0]["sentences"], r["passages"], q["gold"]),
                     citation_hit_final=cited_hits_gold(r["sentences"], r["passages"], q["gold"])
                     if r["status"] == "answered" else None,
                     retrieval_hit=any(min(p["end"], ge) > max(p["start"], gs)
                                       for p in r["passages"] for gs, ge in q["gold"]))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(queries)}] {r['status']:<10} {q['query'][:70]}")
    print("Saved", out)


if __name__ == "__main__":
    main()
