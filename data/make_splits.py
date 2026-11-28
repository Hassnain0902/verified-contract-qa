"""Random 80/20 split of contracts (whole contracts, never individual clauses).

Everything downstream - retrieval eval, end-to-end runs, and the leakage filter on
verifier training data - uses data/splits.json, so the test contracts stay unseen.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vcqa.config import add_config_args, load_config, resolve  # noqa: E402
from vcqa.ingest import ContractStore  # noqa: E402

if __name__ == "__main__":
    ap = add_config_args(argparse.ArgumentParser())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    docs = ContractStore(resolve(cfg["corpus"]["root"]), cfg["corpus"]["pattern"]).list()
    if not docs:
        sys.exit("No contracts found - run data/download_legalbenchrag.py first.")
    random.Random(args.seed).shuffle(docs)
    n_test = round(len(docs) * args.test_frac)
    splits = {"seed": args.seed, "test": sorted(docs[:n_test]), "train": sorted(docs[n_test:])}
    out = resolve(cfg["splits_file"])
    out.write_text(json.dumps(splits, indent=1))
    print(f"{len(splits['train'])} train / {len(splits['test'])} test contracts -> {out}")
