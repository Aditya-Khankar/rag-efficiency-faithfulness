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
