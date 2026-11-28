"""Evaluate a verifier (zero-shot NLI or fine-tuned) on prepared sentence files.

  python eval/eval_verifier.py --model models/verifier-stage2 \
      --data data/prepared/ragbench_cuad_test.jsonl data/prepared/ragtruth_qa_test.jsonl
  python eval/eval_verifier.py --model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli --data ...   # baseline
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.metrics import auroc, bootstrap_ci, ece, prf_unsupported  # noqa: E402
from vcqa.verify import Verifier  # noqa: E402


def report(name, y, p, threshold):
    m = prf_unsupported(y, p, threshold)
    ci = {k: bootstrap_ci(lambda a, b, k=k: prf_unsupported(a, b, threshold)[k], y, p, n=500)
          for k in ("precision", "recall", "f1")}
    res = {"data": name, "n": len(y), "unsupported_rate": float(np.mean(y == 0)), "threshold": threshold,
           **{k: m[k] for k in ("precision", "recall", "f1")}, "ci95": ci,
           "ece": ece(y, p), "auroc_unsupported": auroc(y == 0, 1 - p),
           "sweep": [{"t": t, **{k: v for k, v in prf_unsupported(y, p, t).items() if k in ("precision", "recall", "f1")}}
                     for t in np.round(np.arange(0.1, 1.0, 0.1), 2).tolist()]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    v = Verifier(args.model)
    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    results = []
    for fn in args.data:
        rows = [json.loads(line) for line in open(fn, encoding="utf-8")][: args.max_rows]
        p = v.score_pairs([r["premise"] for r in rows], [r["hypothesis"] for r in rows])
        y = np.array([r["label"] for r in rows])
        res = report(Path(fn).stem, y, p, args.threshold)
        results.append(res)
        print(f"{res['data']}: n={res['n']} unsupported={res['unsupported_rate']:.1%} "
              f"P={res['precision']:.3f} R={res['recall']:.3f} F1={res['f1']:.3f} "
              f"[{res['ci95']['f1'][0]:.3f}, {res['ci95']['f1'][1]:.3f}] ECE={res['ece']:.3f} "
              f"AUROC={res['auroc_unsupported']:.3f}")
    tag = Path(args.model).name
    (out_dir / f"verifier_{tag}.json").write_text(json.dumps({"model": args.model, "results": results}, indent=1))
    print("Saved", out_dir / f"verifier_{tag}.json")


if __name__ == "__main__":
    main()
