# RAG Efficiency vs Faithfulness

This repository studies the relationship between approximate vector search (FAISS), retrieved-passage order, and grounded answer quality on HotpotQA (distractor). It compares four index families (Flat, IVF, HNSW, PQ), measures passage-order sensitivity, evaluates a local NLI faithfulness verifier against a 50-answer human-labeled sample, and tests complexity-based routing trained on a separate 100-question tuning split against fixed index settings on 300 held-out evaluation questions.

## Dataset and attribution

- Dataset: [`hotpotqa/hotpot_qa`](https://huggingface.co/datasets/hotpotqa/hotpot_qa), configuration `distractor`, pinned Hugging Face revision `1908d6afbbead072334abe2965f91bd2709910ab`.
- Splits: 300 held-out evaluation questions, 100 separate tuning questions, and 2,600 background training questions (3,000 source questions total; 28,600 deduplicated passages).
- License: HotpotQA is distributed under **CC BY-SA 4.0**. Cite the original HotpotQA paper (Yang et al., 2018) and follow CC BY-SA 4.0 attribution and share-alike terms when redistributing derived artifacts.

## Models and configuration

All experiment settings are pinned in [`config/experiment.yaml`](config/experiment.yaml):

| Role | Model ID | Notes |
|---|---|---|
| Passage & query embeddings | `sentence-transformers/all-MiniLM-L6-v2` | CPU, float32, L2-normalized, 384 dims |
| Answer generation | `gemini-3.1-flash-lite` | Google AI Studio (`google-genai`, Interactions API), temperature `0`, `max_output_tokens=256` |
| Claim faithfulness verifier | `cross-encoder/nli-deberta-v3-base` | CPU, revision `main`, `max_length=512`, `entailment_threshold=0.5` |

API keys are read from a local, Git-ignored `.env` file (`GEMINI_API_KEY`). Copy `.env.example` to `.env` if reproducing hosted-generation steps; never commit a populated `.env` file. (`GROQ_API_KEY` is listed as a blank placeholder only for an optional verifier-labeling CLI helper and was not used in the reported results.)

## Setup

Python 3.11 or later is required. Embedding, FAISS search, and NLI scoring run on CPU.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -e .
```

Pinned package versions are also listed in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml).

## Pipeline stages and reproduction

All `*-plan` and local analysis commands make zero hosted-model API calls. Hosted-generation commands require an explicit `--max-api-calls` cap and cache responses locally in `outputs/cache/gemini_interactions.sqlite3`.

1. **Data preparation and embeddings** (`step1`, `embed-corpus`)
   ```powershell
   python -m rag_efficiency.cli step1
   ```
   Builds the deduplicated corpus, disjoint evaluation/tuning splits, and normalized CPU embeddings (summary in [`outputs/step1_data_summary.csv`](outputs/step1_data_summary.csv)). Can re-run embeddings alone with `embed-corpus`.

2. **FAISS index benchmark** (`step2`)
   ```powershell
   python -m rag_efficiency.cli step2
   ```
   Benchmarks Flat plus three candidates each for IVF, HNSW, and PQ on the 100-question tuning split (5 repetitions per query, inner-product metric, `top_k=10`). Selected settings maximize Recall@10 with index-query p95 latency and serialized size as tie-breakers. Aggregate metrics are in [`outputs/index_benchmark_summary.csv`](outputs/index_benchmark_summary.csv); per-query raw timings are withheld locally.

   | Family | Selected setting | Recall@10 | Index-query p95 (ms) | Serialized bytes |
   |---|---|---:|---:|---:|
   | Flat | `flat` | 1.000 | 3.114 | 43,929,645 |
   | IVF | `nlist=256, nprobe=16` | 0.872 | 0.241 | 44,553,803 |
   | HNSW | `m=32, ef_construction=200, ef_search=128` | 0.999 | 0.650 | 51,712,514 |
   | PQ | `m=64, nbits=8, nlist=128, nprobe=16` | 0.739 | 0.552 | 2,650,228 |

   These latencies are **index-query p95** on the tuning split, not end-to-end RAG latency including hosted answer generation.

3. **Grounded generation across index families** (`step3-plan`, `step3-run`, `step3-analyze`)
   ```powershell
   python -m rag_efficiency.cli step3-plan
   python -m rag_efficiency.cli step3-run --max-api-calls 500
   python -m rag_efficiency.cli step3-analyze
   ```
   Generates 1,200 question-family rows (300 evaluation questions × 4 index families; 754 distinct prompt hashes due to shared contexts) using `gemini-3.1-flash-lite` under the configured rate limits (15 RPM, 250K TPM, 500 RPD checked 2026-12-31). Summary metrics and paired bootstrap intervals vs Flat are in [`outputs/step3_summary.csv`](outputs/step3_summary.csv).

4. **Passage-order sensitivity** (`step4-plan`, `step4-run`, `step4-analyze`)
   ```powershell
   python -m rag_efficiency.cli step4-plan
   python -m rag_efficiency.cli step4-run --max-api-calls 500
   python -m rag_efficiency.cli step4-analyze
   ```
   Reorders the Flat top-10 passages across eight conditions (`original`, five seeded random permutations, `gold_first`, `gold_last`) using one order-neutral prompt wording across all conditions. Random orders changed answers in about 10.3–11.7% of cases; `gold_first` changed answers in 3.5% of the 288 questions with retrieved gold support and `gold_last` in 12.2%. Token F1 deltas vs `original` have 95% bootstrap intervals that cross zero. Summaries are in [`outputs/step4_order_summary.csv`](outputs/step4_order_summary.csv) and [`outputs/step4_f1_by_gold_position.csv`](outputs/step4_f1_by_gold_position.csv).

5. **Local NLI claim verifier** (`step5-plan`, `step5-run`, `step5-sheet`, `step5-evaluate-labels`)
   ```powershell
   python -m rag_efficiency.cli step5-plan
   python -m rag_efficiency.cli step5-run
   python -m rag_efficiency.cli step5-sheet
   python -m rag_efficiency.cli step5-evaluate-labels
   ```
   Splits each answer into sentence/semicolon claims and scores each claim against every retrieved passage with `cross-encoder/nli-deberta-v3-base` (`entailment_threshold=0.5`). Against a small 50-answer human-labeled sample (48 supported, 2 unsupported), the NLI verifier achieved precision 1.000, recall 0.521, and F1 0.685 (`tp=25, fp=0, fn=23, tn=2`); the token-overlap baseline (threshold 0.8) achieved precision 0.920, recall 0.479, and F1 0.630 (`tp=23, fp=2, fn=25, tn=0`). Because the sample is small and heavily imbalanced, and recall is low (0.521), treat NLI faithfulness scores cautiously: the verifier rejected 23 of 48 human-supported answers in the labeled sample.

6. **Complexity-based routing** (`step6-plan`, `step6-run`, `step6-score`, `step6-fit`, `step6-evaluate`)
   ```powershell
   python -m rag_efficiency.cli step6-plan
   python -m rag_efficiency.cli step6-run --max-api-calls 300
   python -m rag_efficiency.cli step6-score
   python -m rag_efficiency.cli step6-fit
   python -m rag_efficiency.cli step6-evaluate
   ```
   Generated and NLI-scored 100 tuning questions across the four index settings (400 tuning rows), fitted a deterministic question-complexity threshold, and evaluated on the 300 held-out questions. The fitted threshold was `0`, routing all 300 questions to IVF (`IVF: 300`). It matched fixed IVF at NLI-measured faithfulness `0.547` and index-query retrieval p95 `0.241` ms. **The router did not improve over fixed IVF and did not switch between indexes; this is a null result.** Policy and summary outputs are in [`outputs/step6_controller_policy.json`](outputs/step6_controller_policy.json) and [`outputs/step6_controller_summary.csv`](outputs/step6_controller_summary.csv).

**Report generation** (`step8-plan`, `step8-report`)
```powershell
python -m rag_efficiency.cli step8-plan
python -m rag_efficiency.cli step8-report
```
Regenerates the results section below, [`outputs/one_page_writeup.md`](outputs/one_page_writeup.md), [`outputs/cv_bullets.md`](outputs/cv_bullets.md), [`outputs/rag_experiment_one_page.pdf`](outputs/rag_experiment_one_page.pdf), and the summary plots from saved CSVs with zero API calls.

## Artifacts included vs. withheld

**Included aggregate artifacts** (safe to inspect without row-level labels or raw generations):
- `outputs/step1_data_summary.csv`
- `outputs/index_benchmark_summary.csv`, `outputs/index_benchmark_latency_recall.png`
- `outputs/step3_summary.csv`, `outputs/step3_quality_by_index.png`
- `outputs/step4_order_summary.csv`, `outputs/step4_f1_by_gold_position.csv`, `outputs/step4_position_effects.png`
- `outputs/step6_controller_policy.json`, `outputs/step6_controller_summary.csv`, `outputs/step6_latency_faithfulness.png`
- `outputs/one_page_writeup.md`, `outputs/cv_bullets.md`, `outputs/rag_experiment_one_page.pdf`
- [`VERIFICATION_LOG.md`](VERIFICATION_LOG.md)

**Withheld (Git-ignored):**
- Secrets and environments: `.env`, `.venv/`, `*.egg-info/`
- Datasets, embeddings, model caches, and SQLite caches: `data/raw/*`, `data/processed/*`, `outputs/cache/`, `models/*` (size and upstream redistribution terms)
- Row-level labeling sheets, prompts, raw generated answers, passage manifests, and per-claim/per-answer scores: `outputs/LABEL_SHEET_1.csv`, `outputs/LABEL_SHEET_1_GEMINI.csv`, `outputs/rag_answers_raw.csv`, `outputs/step4_order_manifest.csv`, `outputs/step4_position_answers.csv`, `outputs/step5_claim_scores.csv`, `outputs/step5_answer_scores.csv`, `outputs/step5_label_evaluation_rows.csv`, `outputs/step5_manifest.json`, `outputs/step6_tuning_manifest.csv`, `outputs/step6_tuning_raw.csv`, `outputs/step6_tuning_faithfulness.csv`, `outputs/step6_controller_candidates.csv`, `outputs/step6_controller_eval_rows.csv`, `outputs/index_benchmark_raw.csv`, `outputs/step3_interim_summary.csv`, `outputs/step3_prompt_examples.txt` (size, privacy, labeling data, and avoiding redistribution of raw HotpotQA passages)

## License

The code in this repository is licensed under the MIT License; see [`LICENSE`](LICENSE). The underlying HotpotQA dataset remains governed by CC BY-SA 4.0.

<!-- GENERATED RESULTS START -->
## Results (generated from saved CSVs)

Gemini model: `gemini-3.1-flash-lite`. Step 3 includes 1200 answer-condition rows.

### Answer quality

| Index | Questions | Exact match | Token F1 |
|---|---:|---:|---:|
| FLAT | 300 | 0.387 | 0.470 |
| IVF | 300 | 0.353 | 0.427 |
| HNSW | 300 | 0.387 | 0.470 |
| PQ | 300 | 0.377 | 0.440 |

### Retrieval benchmark

| Index | Recall@10 | p95 query latency (ms) |
|---|---:|---:|
| FLAT | 1.000 | 3.114 |
| IVF | 0.872 | 0.241 |
| HNSW | 0.999 | 0.650 |
| PQ | 0.739 | 0.552 |

### Position bias

| Order | n | Flip rate | Token F1 change vs original | 95% CI |
|---|---:|---:|---:|---:|
| original | 300 | 0.000 | +0.000 | [+0.000, +0.000] |
| random_1 | 300 | 0.117 | -0.023 | [-0.048, +0.001] |
| random_2 | 300 | 0.113 | -0.019 | [-0.046, +0.007] |
| random_3 | 300 | 0.117 | -0.014 | [-0.044, +0.015] |
| random_4 | 300 | 0.103 | -0.021 | [-0.047, +0.003] |
| random_5 | 300 | 0.107 | -0.008 | [-0.036, +0.018] |
| gold_first | 288 | 0.035 | +0.002 | [-0.008, +0.013] |
| gold_last | 288 | 0.122 | -0.010 | [-0.038, +0.017] |

### Claim verifier

| Method | n | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| NLI verifier | 50 | 1.000 | 0.521 | 0.685 |
| Token-overlap baseline | 50 | 0.920 | 0.479 | 0.630 |

### Complexity-based routing

| Policy | n | Faithfulness | Retrieval p95 (ms) |
|---|---:|---:|---:|
| complexity_controller | 300 | 0.547 | 0.241 |
| flat | 300 | 0.513 | 3.114 |
| ivf | 300 | 0.547 | 0.241 |
| hnsw | 300 | 0.513 | 0.650 |
| pq | 300 | 0.543 | 0.552 |

Fitted route threshold: 0; held-out route counts: IVF: 300.
The router did not improve over fixed IVF and did not switch between indexes; this is a null result.

### Limitations

- Results use HotpotQA distractor and one pinned generation model (`gemini-3.1-flash-lite`).
- Faithfulness uses a local NLI verifier evaluated on a small 50-answer human-labeled sample (48 supported, 2 unsupported); low recall (0.521) reflects 23 false rejections of human-supported answers (25/48 supported caught).
- Retrieval latency is measured index-query p95 and excludes hosted answer-generation latency.
- Claims are split at sentence and semicolon boundaries; NLI compares each claim with passages separately.

### CV bullets

- Evaluated RAG answer quality on 300 HotpotQA questions across four FAISS index families; FLAT achieved token F1 0.470 and exact match 0.387.
- Evaluated complexity-based routing on 300 held-out questions; the fitted rule selected IVF: 300 (threshold 0) with faithfulness 0.547 and index-query retrieval p95 0.241 ms, a null result that did not improve over fixed IVF.

### Generated plots

- `outputs/step3_quality_by_index.png`
- `outputs/step4_position_effects.png`
- `outputs/step6_latency_faithfulness.png`

<!-- GENERATED RESULTS END -->
