"""Export answer sentences from a run to a CSV for hand-labeling (aim for 150-200 sentences).

Fill the `human_supported` column with 1 (the cited text fully supports the sentence)
or 0 (it doesn't, or adds anything not in the text). Label WITHOUT looking at
`verifier_support` - hide that column in Excel while labeling.

  python eval/make_audit_set.py reports/runs/qwen3b.jsonl --max-queries 60
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--max-queries", type=int, default=60)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results = [json.loads(line) for line in open(args.run, encoding="utf-8")][: args.max_queries]
    out = Path(args.out or Path(args.run).with_suffix(".audit.csv"))
    fields = ["row_id", "qid", "attempt", "sentence_idx", "doc_id", "question", "sentence", "cites",
              "cited_text", "verifier_support", "human_supported", "notes"]
    n = 0
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            ptext = {p["pid"]: p["text"] for p in r["passages"]}
            for a, attempt in enumerate(r["attempts"]):
                for si, s in enumerate(attempt["sentences"]):
                    cited = s["cites"] or list(ptext)
                    w.writerow({"row_id": f"{r['qid']}-{a}-{si}", "qid": r["qid"], "attempt": a, "sentence_idx": si,
                                "doc_id": r["doc_id"], "question": r["question"], "sentence": s["clean"],
                                "cites": " ".join(f"P{c}" for c in s["cites"]) or "(none)",
                                "cited_text": "\n---\n".join(f"[P{c}] {ptext[c]}" for c in cited if c in ptext),
                                "verifier_support": "" if s.get("support") is None else round(s["support"], 4),
                                "human_supported": "", "notes": ""})
                    n += 1
    print(f"Wrote {n} sentences to {out}")


if __name__ == "__main__":
    main()
