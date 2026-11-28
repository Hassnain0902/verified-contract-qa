# Verified Contract QA

A RAG system that answers questions about a contract, **cites the clause it relied on, checks every
sentence of its own answer against that clause, and refuses to answer when the check fails.**

> Research prototype. **Not legal advice.** Covers US commercial contracts (CUAD) and its 41 clause types only.

Central claim to test: *retrieval and citation alone aren't enough* - measure the unsupported-sentence
rate before and after adding a trained verifier, and quantify the answer-coverage trade-off.

```
question ─► BM25 + embeddings ─► RRF fusion ─► cross-encoder re-rank ─► top-4 passages [P1..P4]
                                                                              │
             answer / regenerate once / abstain ◄── DeBERTa verifier ◄── small LLM answers with [P#] citations
```

## How it works

| Stage | File | What it does |
|---|---|---|
| Ingest | `src/vcqa/ingest.py` | ~1200-char chunks with 200-char overlap, cut at paragraph/sentence boundaries, **exact char offsets kept** |
| Retrieve | `src/vcqa/retrieval.py` | BM25 + `bge-small-en-v1.5` embeddings, scoped to the chosen contract, merged with reciprocal rank fusion |
| Re-rank | `src/vcqa/rerank.py` | `bge-reranker-v2-m3` scores the top 20, keeps 4 |
| Generate | `src/vcqa/generate.py` | Qwen2.5 via Ollama (laptop) or HF (Kaggle); must cite `[P#]` per sentence or say `NOT_FOUND` |
| Verify | `src/vcqa/verify.py` | Each sentence vs. its cited passage(s) → P(supported) |
| Decide | `src/vcqa/pipeline.py` | All ≥ threshold → answer. Otherwise regenerate once with the flagged sentences. Still failing → abstain and show the closest passage |

The vector store is a numpy array per contract (a contract has at most a few hundred chunks, so FAISS
would add nothing). Embeddings are cached in `data/cache/`.

## Setup

**Windows (PowerShell), Python 3.11:**
```powershell
git clone https://github.com/Hassnain0902/verified-contract-qa.git
cd verified-contract-qa
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```

**Linux / macOS / Kaggle:**
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q
```

**Generator:** install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`. The config sets
`num_ctx: 8192` - Ollama's default (2048) silently cuts off passages.

## Quick demo (no downloads besides the models)

```bash
python app/app.py --set rerank.enabled=false
```
Uses `data/sample/` (a short made-up agreement) until the real corpus is downloaded. Try
*"Can this agreement be assigned without consent?"* or *"How much notice is needed to terminate?"*.
Sentences are green (verified) or red (unsupported), cited passages are highlighted in the contract, and
the threshold slider in Settings shows the accuracy/coverage trade-off live.

## Full reproduction

Heavy steps (marked ⚡) belong on a Kaggle GPU: `notebooks/kaggle_gpu.ipynb` runs them in order.

```bash
# 1. Data
python data/download_legalbenchrag.py        # CUAD contracts + 4,042 CUAD queries with char spans
python data/make_splits.py                   # 80/20 split by WHOLE contract -> data/splits.json
python data/download_ragtruth.py

# 2. Retrieval ablation (BM25 / dense / hybrid / +rerank), Precision@k & Recall@k
python eval/eval_retrieval.py --ks 1 2 4 8

# 3. Verifier data (leakage-filtered against test contracts) and training ⚡
python train/prepare_verifier_data.py ragbench
python train/prepare_verifier_data.py ragtruth --tasks QA
python train/train_verifier.py --train "data/prepared/ragbench_*_train.jsonl" \
    --dev data/prepared/ragbench_cuad_dev.jsonl --out models/verifier-stage1 --max-train 100000
python train/train_verifier.py --init models/verifier-stage1 \
    --train data/prepared/ragbench_cuad_train.jsonl --dev data/prepared/ragbench_cuad_dev.jsonl \
    --out models/verifier-stage2 --epochs 2
#    repeat both with --seed 1 and --seed 2 for intervals

# 4. Verifier eval: in-domain (RAGBench-CUAD) and out-of-domain (RAGTruth). Run the zero-shot NLI model too as a baseline.
python eval/eval_verifier.py --model models/verifier-stage2 \
    --data data/prepared/ragbench_cuad_test.jsonl data/prepared/ragtruth_qa_test.jsonl

# 5. End-to-end on test contracts, then hand-label
python eval/run_batch.py --n 200 --tag qwen3b --set verifier.model=models/verifier-stage2
python eval/make_audit_set.py reports/runs/qwen3b.jsonl --max-queries 60
#    -> fill the human_supported column (1/0) in reports/runs/qwen3b.audit.csv
python eval/analyze_run.py reports/runs/qwen3b.jsonl --labels reports/runs/qwen3b.audit.csv
```

Any config value can be changed with `--set`, which is how ablations are run:
`--set retrieval.mode=bm25`, `--set rerank.enabled=false`, `--set verifier.threshold=0.7`,
`--set generator.model=qwen2.5:7b`, `--set pipeline.regenerate=false`.

### Hand-labeling guide (the most honest test)
For each row in the audit CSV, read only `sentence` and `cited_text` (hide `verifier_support`).
Mark `1` if the cited text alone fully supports the sentence, `0` if it's contradicted, adds
anything not stated, or cites the wrong passage. Aim for 150-200 sentences. Labeling the first
answer of every sampled query, plus any regenerated answers, gives you both the "verifier off" and
"verifier on" rates and the risk-coverage curve from one set of labels.

## Evaluation plan → script

| What | Script | Output |
|---|---|---|
| Retrieval P@k / R@k (char level), all retrieval ablations | `eval/eval_retrieval.py` | `reports/retrieval_*.md` |
| Verifier P/R/F1 for *unsupported*, ECE, AUROC, threshold sweep | `eval/eval_verifier.py` | `reports/verifier_*.json` |
| Faithfulness off vs on, coverage, citation hit rate, risk-coverage plot | `eval/run_batch.py` → `eval/analyze_run.py` | `reports/runs/*.analysis.md`, `*.png` |

All tables use 95% bootstrap intervals. No result numbers are claimed here until they are measured.

## Data traps and how the code handles them

- **Split leakage:** `make_splits.py` holds out whole contracts. `prepare_verifier_data.py` drops any
  RAGBench example whose documents contain text from a held-out test contract, and any RAGBench
  train/dev example that shares a document with RAGBench test. It prints how many were dropped.
- **Label circularity:** RAGBench labels came from GPT-4, and verifier-judged rates grade the verifier
  with itself. `analyze_run.py` labels those numbers "proxy (circular)". Headline numbers come from your hand labels.
- **Domain shift:** the verifier is evaluated on RAGBench-CUAD (in-domain), RAGTruth QA (general domain),
  and your own pipeline's answers.
- **Minority class:** unsupported is the positive class, the training loss is class-weighted, and accuracy is never reported alone.
- **Precision:** the verifier trains in full FP32 (DeBERTa-v3 has been reported unstable in BF16).

## Known limitations

- Retrieval eval is **contract-scoped** (the user picks the contract), which is easier than LegalBench-RAG's whole-corpus setting.
- CUAD's own clause-extraction metric (AUPR, precision at 80% recall) needs a span extractor; this system retrieves ~1200-char passages, so that comparison isn't implemented. Cite the paper's 47.8 / 44.0 only as context.
- A verifier reduces hallucinations but does not eliminate them. RAGBench labels are from an LLM, and RAGTruth responses are from older generators, so transfer to your generator isn't guaranteed.
- Aggressive thresholds lower error but also coverage; the risk-coverage curve shows the trade-off.
- The sentence splitter is regex-based and can split on abbreviations like "Sec. 5".

## Licenses (check before publishing)

| Item | License | Checked? |
|---|---|---|
| CUAD | CC BY 4.0 | per CUAD site |
| LegalBench-RAG | not stated in what I could find | **verify** |
| RAGBench | CC BY 4.0 | per dataset card |
| RAGTruth | MIT | LICENSE file in repo |
| `bge-small-en-v1.5` (MIT), `bge-reranker-v2-m3` (Apache-2.0), `DeBERTa-v3-base-mnli-fever-anli` (MIT) | as listed | check model cards |
| Qwen2.5-3B | Qwen Research License (non-commercial); 1.5B and 7B are Apache-2.0 | **verify on the model card** |

## Repository layout

```
configs/default.yaml     all settings
data/                    download + split scripts only (data itself is git-ignored); data/sample/ is a toy contract
src/vcqa/                ingest, retrieval, rerank, generate, verify, pipeline, metrics, benchmark
train/                   verifier data prep + training
eval/                    retrieval, verifier, end-to-end, audit set, analysis
app/app.py               Gradio demo
notebooks/kaggle_gpu.ipynb
reports/                 results tables and plots
tests/                   fast tests with fake models (run in CI)
```
