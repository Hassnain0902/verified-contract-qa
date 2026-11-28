"""Faithfulness (verifier off vs on), abstention, citation quality, and risk-coverage.

  python eval/analyze_run.py reports/runs/qwen3b.jsonl --labels reports/runs/qwen3b.audit.csv

Without --labels, only verifier-judged ("proxy") numbers are produced. Those are
circular - the verifier grading itself - so the headline numbers need human labels.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.metrics import auroc, bootstrap_ci, ece, prf_unsupported, risk_coverage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--labels", default=None)
    args = ap.parse_args()

    results = [json.loads(line) for line in open(args.run, encoding="utf-8")]
    th = results[0]["threshold"]
    labels = {}
    if args.labels:
        with open(args.labels, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["human_supported"].strip() in ("0", "1"):
                    labels[(int(row["qid"]), int(row["attempt"]), int(row["sentence_idx"]))] = int(row["human_supported"])
    mean = lambda a: float(np.mean(a)) if len(a) else float("nan")  # noqa: E731
    ci = lambda a: bootstrap_ci(mean, np.asarray(a, float)) if len(a) else (float("nan"),) * 2  # noqa: E731
    fmt = lambda a: f"{mean(a):.3f} [{ci(a)[0]:.3f}, {ci(a)[1]:.3f}] (n={len(a)})"  # noqa: E731

    n = len(results)
    status = Counter(r["status"] for r in results)
    reasons = Counter(r["reason"] for r in results if r["status"] == "abstained")
    L = [f"# Analysis of `{Path(args.run).name}`\n", f"Queries: {n}, threshold: {th}\n",
         "## Decisions", f"- Coverage (answered with verifier on): {status['answered'] / n:.1%}",
         f"- Status counts: {dict(status)}", f"- Abstain reasons: {dict(reasons)}",
         f"- Retrieval hit (any passage overlaps gold): {mean([r['retrieval_hit'] for r in results]):.1%}",
         f"- Citation hit, first answer: {mean([r['citation_hit_first'] for r in results]):.1%}",
         f"- Citation hit, verified answers: {mean([r['citation_hit_final'] for r in results if r['status'] == 'answered']):.1%}\n"]

    # ---- faithfulness: off = first answer of every query, on = what the user is shown ----
    off_h, on_h, off_p, missing = [], [], [], 0
    for r in results:
        for si, s in enumerate(r["attempts"][0]["sentences"]):
            if s.get("support") is not None:
                off_p.append(int(s["support"] < th))
            if (r["qid"], 0, si) in labels:
                off_h.append(1 - labels[(r["qid"], 0, si)])
        if r["status"] == "answered":
            a = len(r["attempts"]) - 1
            for si in range(len(r["sentences"])):
                key = (r["qid"], a, si)
                if key in labels:
                    on_h.append(1 - labels[key])
                else:
                    missing += 1
    L += ["## Unsupported-sentence rate",
          f"- Verifier OFF, human-labeled: {fmt(off_h) if off_h else 'no labels'}",
          f"- Verifier ON (shown answers), human-labeled: {fmt(on_h) if on_h else 'no labels'}"
          + (f" - {missing} shown sentences unlabeled" if labels and missing else ""),
          f"- Verifier OFF, verifier-judged proxy (circular): {fmt(off_p) if off_p else 'n/a'}\n"]

    # ---- verifier vs. human ----
    pairs = [(labels[(r["qid"], a, si)], s["support"]) for r in results for a, att in enumerate(r["attempts"])
             for si, s in enumerate(att["sentences"]) if (r["qid"], a, si) in labels and s.get("support") is not None]
    if pairs:
        y, p = np.array([x for x, _ in pairs]), np.array([x for _, x in pairs])
        m = prf_unsupported(y, p, th)
        L += ["## Verifier vs. your labels", f"- n={len(y)}, human-unsupported rate {np.mean(y == 0):.1%}",
              f"- Unsupported P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}, "
              f"ECE={ece(y, p):.3f}, AUROC={auroc(y == 0, 1 - p):.3f}\n"]

    # ---- risk-coverage on first answers (needs every sentence labeled) ----
    conf, err = [], []
    for r in results:
        sents = r["attempts"][0]["sentences"]
        keys = [(r["qid"], 0, si) for si in range(len(sents))]
        if sents and all(k in labels for k in keys) and all(s.get("support") is not None for s in sents):
            conf.append(min(s["support"] for s in sents))
            err.append(int(any(labels[k] == 0 for k in keys)))
    if len(conf) >= 5:
        cov, risk, aurc = risk_coverage(conf, err)
        L += ["## Risk-coverage (first answers, human-labeled)", f"- Answers: {len(conf)}, AURC={aurc:.3f}",
              "| threshold | coverage | risk (answers with an unsupported sentence) |", "|---|---|---|"]
        c, e = np.array(conf), np.array(err)
        for t in np.round(np.arange(0.0, 1.0, 0.1), 1):
            m = c >= t
            L.append(f"| {t} | {m.mean():.1%} | {e[m].mean() if m.any() else float('nan'):.1%} |")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.plot(cov, risk, lw=2)
            ax.axhline(np.mean(err), ls="--", c="grey", lw=1, label="answer everything")
            ax.set(xlabel="Coverage (fraction of questions answered)", ylabel="Risk (error rate)",
                   title="Risk-coverage", xlim=(0, 1), ylim=(0, None))
            ax.legend(frameon=False)
            fig.tight_layout()
            png = Path(args.run).with_suffix(".risk_coverage.png")
            fig.savefig(png, dpi=200)
            L.append(f"\n![risk-coverage]({png.name})")
        except ImportError:
            pass
    else:
        L.append("## Risk-coverage\nNeeds human labels for every sentence of at least 5 first answers.")

    out = Path(args.run).with_suffix(".analysis.md")
    out.write_text("\n".join(L))
    print("\n".join(L))
    print("\nSaved", out)


if __name__ == "__main__":
    main()
