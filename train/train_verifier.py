"""Fine-tune DeBERTa-v3-base as a binary supported/unsupported sentence verifier.

Trains in full FP32 on purpose: DeBERTa-v3 has been reported to be numerically
unstable in BF16/FP16. Run on a Kaggle GPU.

Stage 1 (all RAGBench domains, from the NLI checkpoint):
  python train/train_verifier.py --train data/prepared/ragbench_*_train.jsonl \
      --dev data/prepared/ragbench_cuad_dev.jsonl --out models/verifier-stage1 --max-train 100000
Stage 2 (CUAD only, continue from stage 1):
  python train/train_verifier.py --init models/verifier-stage1 \
      --train data/prepared/ragbench_cuad_train.jsonl --dev data/prepared/ragbench_cuad_dev.jsonl \
      --out models/verifier-stage2 --epochs 2
Repeat with --seed 1, 2 to report intervals across seeds.
"""
import argparse
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.metrics import auroc, ece, prf_unsupported  # noqa: E402

NLI_START = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def load_rows(patterns, limit=None, seed=0):
    rows = []
    for pat in patterns:
        files = sorted(glob.glob(pat)) or [pat]
        for fn in files:
            with open(fn, encoding="utf-8") as f:
                rows += [json.loads(line) for line in f]
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--init", default=NLI_START)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-train", type=int, default=None, help="subsample training sentences")
    ap.add_argument("--max-dev", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    train_rows = load_rows(args.train, args.max_train, args.seed)
    dev_rows = load_rows(args.dev, args.max_dev, 0)
    n_unsup = sum(r["label"] == 0 for r in train_rows)
    print(f"train: {len(train_rows)} sentences, {n_unsup} unsupported | dev: {len(dev_rows)}")

    tok = AutoTokenizer.from_pretrained(args.init)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.init, num_labels=2, id2label={0: "unsupported", 1: "supported"},
        label2id={"unsupported": 0, "supported": 1}, ignore_mismatched_sizes=True)
    # transformers 5 loads weights in the checkpoint's stored dtype (often fp16). DeBERTa-v3 overflows to NaN
    # in half precision, so force full FP32 for every parameter.
    model = model.float()
    print("model dtype:", next(model.parameters()).dtype)

    def encode(batch):
        enc = tok(batch["premise"], batch["hypothesis"], truncation="only_first", max_length=args.max_length)
        enc["labels"] = batch["label"]
        return enc

    cols = ["premise", "hypothesis", "label"]
    train_ds = Dataset.from_list([{k: r[k] for k in cols} for r in train_rows]).map(encode, batched=True, remove_columns=cols)
    dev_ds = Dataset.from_list([{k: r[k] for k in cols} for r in dev_rows]).map(encode, batched=True, remove_columns=cols)

    # Unsupported is the minority class: weight the loss inversely to frequency.
    pos = max(n_unsup, 1) / len(train_rows)
    weights = torch.tensor([0.5 / pos, 0.5 / (1 - pos)], dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = torch.nn.functional.cross_entropy(out.logits.float(), labels, weight=weights.to(out.logits.device))
            return (loss, out) if return_outputs else loss

    def compute_metrics(pred):
        logits, labels = pred
        p = torch.softmax(torch.tensor(logits, dtype=torch.float32), -1)[:, 1].numpy()
        m = prf_unsupported(labels, p)
        return {"f1_unsupported": m["f1"], "precision_unsupported": m["precision"],
                "recall_unsupported": m["recall"], "ece": ece(labels, p),
                "auroc_unsupported": auroc(np.asarray(labels) == 0, 1 - p)}

    # Build arguments that work on transformers 4.x and 5.x (some names changed or were removed).
    import inspect
    import math

    n_gpu = max(1, torch.cuda.device_count())
    total_steps = math.ceil(len(train_rows) / (args.bs * args.grad_accum * n_gpu)) * args.epochs
    wanted = dict(
        output_dir=args.out + "_ckpt", per_device_train_batch_size=args.bs, per_device_eval_batch_size=args.bs * 2,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_train_epochs=args.epochs,
        warmup_steps=int(0.1 * total_steps), weight_decay=0.01, eval_strategy="epoch",
        evaluation_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1_unsupported", save_total_limit=1, logging_steps=50,
        fp16=False, bf16=False, seed=args.seed, report_to="none")
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" in accepted:
        wanted.pop("evaluation_strategy")
    targs = TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})
    from transformers import TrainerCallback

    class StopOnNaN(TrainerCallback):
        """Fail fast instead of training for an hour on NaN."""

        def on_log(self, args_, state, control, logs=None, **kw):
            loss = (logs or {}).get("loss")
            if loss is not None and not math.isfinite(loss):
                raise RuntimeError(f"Training loss became {loss} at step {state.global_step}. "
                                   "Try --lr 1e-5; check the model is in float32.")

    trainer = WeightedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
                              data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                              callbacks=[StopOnNaN()])
    trainer.train()
    metrics = trainer.evaluate()
    if not math.isfinite(metrics.get("eval_loss", 0.0)):
        raise RuntimeError("Evaluation loss is NaN - the model is broken, not saving it.")
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    Path(args.out, "train_info.json").write_text(json.dumps({"args": vars(args), "dev_metrics": metrics}, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
