# 📄 Verified Contract QA

**Ask a question about a contract and get an answer you can check, or an honest "I can't find that".**

Contracts are long, and AI chatbots often make up clauses that aren't there. This project is an AI
assistant for contracts that is built to **not** do that:

1. **It only reads the contract.** It finds the 4 most relevant clauses and answers from those alone.
2. **It shows its source.** Every sentence cites the clause it came from, and the exact quoted words are highlighted in the contract.
3. **It checks itself.** A second model (a verifier) reads each sentence next to the cited clause and marks it 🟩 supported or 🟥 not supported.
4. **It refuses when unsure.** If a sentence fails the check, the answer is rewritten once. If it still fails, the app says *"I can't find support for this in the contract"* instead of guessing.

**🇵🇰 Pakistan add-ons:** made-up Pakistani contracts (Karachi tenancy, Lahore employment, Islamabad software services) to try it on;
questions in **Urdu or Roman Urdu** with answers in Urdu; and a **Pakistan law check** that flags clauses touching laws
such as the Contract Act 1872, Stamp Act 1899 or the provincial rent laws, as pointers to discuss with a lawyer.

> ⚠️ Research / student project. **Not legal advice.** The Pakistan law pointers are keyword-based and unverified.

### Example (illustrative)
> **Q:** Can the tenant sublet the flat? *(Karachi tenancy agreement)*
> **A:** 🟩 No. The tenant "shall not sublet, assign or part with possession of the whole or any part of the Premises without the prior written consent of the Landlord" **[P2]**
>
> **Q:** Is there a most-favored-nation clause?
> **A:** ⛔ I can't find support for this in the contract.

<!-- Add a screenshot of the app as assets/demo.png and uncomment:
![Demo](assets/demo.png) -->

### What makes it a research project (not just a chatbot)
The question it answers: *are retrieval and citations enough to stop hallucination?* It measures the
share of unsupported sentences **with the verifier off vs on**, on 500+ real US contracts (CUAD / LegalBench-RAG)
plus a hand-labelled audit set, and plots the **risk-coverage trade-off**: how much error drops when the system
answers fewer questions. The verifier is a DeBERTa-v3 model fine-tuned on RAGBench and tested on RAGTruth.

### Tech stack
Python · BM25 + `bge-small` embeddings (hybrid search, reciprocal rank fusion) · optional `bge-reranker-v2-m3` ·
Qwen2.5 via Ollama (local) or Llama 3.3 70B via Groq (cloud) · DeBERTa-v3 verifier · Gradio UI.

```
question ─► BM25 + embeddings ─► RRF fusion ─► (re-rank) ─► top-4 clauses [P1..P4]
                                                                   │
        answer / rewrite once / refuse ◄── DeBERTa verifier ◄── LLM answers citing [P#]
```

## Project status

| Part | Status |
|---|---|
| Hybrid retrieval, cited answers, sentence verifier, rewrite-or-refuse logic | ✅ Working |
| Web demo (English, Urdu, Roman Urdu; local or cloud model; Pakistani sample contracts and law pointers) | ✅ Working |
| Evaluation scripts (retrieval, verifier, faithfulness, risk-coverage) and fast tests with CI | ✅ Ready |
| Retrieval results on LegalBench-RAG (CUAD) | ✅ First run done (see Results) |
| Re-ranker and larger-k retrieval experiments | ✅ Done: re-ranking nearly doubles top-4 hit rate |
| Verifier fine-tuning on Kaggle (`notebooks/kaggle_gpu.ipynb`) | ⏳ Planned |
| Hand-labelled audit set and headline numbers (verifier off vs on) | ⏳ Planned |

Results will be added to `reports/` as they are measured; no numbers are claimed before then.

## Results so far

**Retrieval** on LegalBench-RAG CUAD: 200 queries from the 92 held-out test contracts (seeded 80/20 split of
462 contracts by whole contract). Retrieval is scoped to the gold contract. Brackets are 95% bootstrap intervals.

| Method | Gold clause in top 1 | Gold clause in top 4 | Gold clause in top 8 | Char recall@4 |
|---|---|---|---|---|
| BM25 (keywords) | 5.8% [2.8, 9.0] | 27.0% [20.9, 32.6] | – | 23.4% |
| Embeddings (`bge-small-en-v1.5`) | 4.9% [2.2, 7.7] | 28.5% [23.0, 34.2] | – | 23.4% |
| Hybrid (RRF) | 4.2% [1.7, 7.0] | 29.6% [23.9, 35.1] | 48.7% [42.4, 55.6] | 24.5% |
| **Hybrid + re-ranker** (`bge-reranker-v2-m3`, top 20 re-scored) | **17.0% [12.4, 21.6]** | **51.5% [44.5, 57.3]** | **63.4% [57.0, 69.5]** | **46.5%** |

What this shows:
- **The re-ranker is the biggest single improvement:** top-4 hit rate rises from 29.6% to 51.5%, and top-1 from 4.2% to 17.0%.
  The intervals do not overlap, so this is a clear gain, not noise.
- **Keyword vs embedding vs hybrid barely differ** on their own (intervals overlap); how candidates are *ranked* matters more than how they are found.
- **Retrieval is still the bottleneck:** even with re-ranking, about half the queries have no gold clause in the 4 passages
  the generator sees. For those, the right behaviour is to refuse, which is what the verifier and abstention step are for.
- **Passing 8 passages instead of 4** raises the hit rate to 63.4%, a trade-off against a longer prompt and slower generation.
- Precision is low by design (~1200-char passages vs short gold snippets); recall is what matters for the generator.

Next: use the re-ranker for the end-to-end runs (`--set rerank.enabled=true`), then train the verifier.

## How it works

| Stage | File | What it does |
|---|---|---|
| Ingest | `src/vcqa/ingest.py` | ~1200-char chunks with 200-char overlap, cut at paragraph/sentence boundaries, **exact char offsets kept** |
| Retrieve | `src/vcqa/retrieval.py` | BM25 + `bge-small-en-v1.5` embeddings, scoped to the chosen contract, merged with reciprocal rank fusion |
| Re-rank | `src/vcqa/rerank.py` | `bge-reranker-v2-m3` scores the top 20, keeps 4 (off by default in the app; on for evaluation) |
| Generate | `src/vcqa/generate.py` | Qwen2.5 via Ollama (laptop), Groq cloud API, or HF (Kaggle); must cite `[P#]` per sentence or say `NOT_FOUND` |
| Urdu | `src/vcqa/lang.py` | Urdu/Roman Urdu question → English; verified English answer → Urdu (the translation itself is not verified, so English is always shown) |
| Pakistan law | `src/vcqa/pk_hints.py` | Keyword rules → law pointers with a "check with a lawyer" note |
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

**Answer model, pick one (or both, and switch in the app's Settings):**
- **Local (private, slower):** install [Ollama](https://ollama.com), then `ollama pull qwen2.5:1.5b`
  (fastest on CPU; `qwen2.5:3b` gives better answers at about half the speed: `--set generator.model=qwen2.5:3b`).
- **Cloud (fast, ~1-2 s per answer):** get a free key at [console.groq.com/keys](https://console.groq.com/keys),
  copy `.env.example` to `.env`, and paste it after `GROQ_API_KEY=`. `.env` is git-ignored; never commit your key.
  Cloud mode sends the question and the 4 retrieved clauses to Groq.

## Run the demo

```bash
python app/app.py
```
Pick a contract, click an example question, or type your own in English, اردو or Roman Urdu. Each answer shows
how long each step took. The **Pakistan law check** tab scans the whole contract. In Settings, the
strictness slider shows the accuracy/coverage trade-off live. After `data/download_legalbenchrag.py`,
the 500+ CUAD contracts appear in the same list.

**Speed tips:** use Cloud mode; or keep Local with `qwen2.5:1.5b`. The re-ranker is off by default for
the app (turn on with `--set rerank.enabled=true` on a GPU). The first question is slower while models load.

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
python eval/run_batch.py --n 200 --tag qwen3b --set generator.model=qwen2.5:3b --set rerank.enabled=true --set verifier.model=models/verifier-stage2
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
| Qwen2.5-3B | Qwen Research License (non-commercial); 1.5B (app default) and 7B are Apache-2.0 | **verify on the model card** |
| Llama 3.3 70B via Groq (cloud mode) | Llama 3.3 Community License; Groq's terms apply to the API | check before publishing |

## Repository layout

```
configs/default.yaml     all settings
data/                    download + split scripts only (data itself is git-ignored); data/sample/ holds the made-up demo contracts
src/vcqa/                ingest, retrieval, rerank, generate, verify, pipeline, metrics, benchmark
train/                   verifier data prep + training
eval/                    retrieval, verifier, end-to-end, audit set, analysis
app/app.py               Gradio demo
notebooks/kaggle_gpu.ipynb
reports/                 results tables and plots
tests/                   fast tests with fake models (run in CI)
```
