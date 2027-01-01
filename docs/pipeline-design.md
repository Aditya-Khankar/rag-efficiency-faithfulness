# Remaining Pipeline Design

This design covers the work after Step 3 generation. It uses the selected Flat, IVF, HNSW, and PQ settings from the index benchmark, keeps question complexity as the controller criterion, and makes each stage resumable. No API calls are made by planning or analysis commands.

## Stage 3 completion (complete as of 2026-12-31)

- Step 3 now has all 1,200 answer rows and all 754 distinct prompts cached. A fresh `step3-plan` reports zero uncached API calls.
- Run `step3-analyze` to validate complete question-family coverage and write four-family means plus paired bootstrap intervals to `outputs/step3_summary.csv`.
- For any future rerun or changed prompt, read the exact uncached prompt count before generation.
- Compare that count with the active Gemini quota shown in AI Studio. Run only with an explicit `--max-api-calls` cap no larger than the available daily allowance.
- Keep the current prompt-hash SQLite cache. Write one answer row per question and selected index setting, including prompt hash, model ID, and run date.
- Verify the final output has 1,200 unique `(question_id, index_family)` pairs, 300 rows per family, nonempty answers, and no duplicate pairs. The exact number of new calls is the plan's uncached count, not the number of CSV rows.

## Stage 4: retrieved-passage position experiment

Use Flat retrieval for the 300 evaluation questions. For each question, create these eight order conditions from the same retrieved passages: original order, five independently seeded random permutations, gold-supporting passages first, and gold-supporting passages last. Keep passage text and membership fixed; only reorder passages. Preserve the relative order within the supporting and nonsupporting groups for the gold-first/last conditions. If no supporting passage is retrieved, retain the original order and record `gold_in_top_k=false`.

Each generated variant is keyed by question ID, condition, ordered passage IDs, prompt version, model ID, and generation settings. Use the same neutral prompt wording for all eight conditions, including the original-order baseline; the Step 3 prompt says passages are ranked and is therefore not reused for this experiment. The no-call plan must list unique missing hashes before a run. Save every answer and order manifest to CSV, with run date and cache key. Report answer-flip rate against original order, token F1 by condition, and paired question-level bootstrap intervals. Do not infer an ordering effect for questions without a retrieved supporting passage.

## Stage 5: claim verifier and human sheet

Split each generated answer into atomic sentence-level claims using a deterministic, versioned splitter. Run the configured CPU NLI model against each claim and each retrieved passage. A claim is supported when at least one retrieved passage is classified as entailment at the configured threshold; preserve all per-passage logits and the aggregate claim decision. An answer is flagged unsupported if any claim is unsupported. Save claim-level and answer-level outputs, including model revision and threshold.

Before scoring against human labels, write `LABEL_SHEET_1.csv` with a seeded random sample of 50 available answers, full question, retrieved passages, answer, and an empty label cell. Include the exact rubric from the project brief. Do not include verifier scores, gold-answer correctness, or predicted flags in the sheet. After the user returns labels, calculate precision, recall, and F1 for the verifier and a token-overlap baseline using the same labeled rows. The threshold and baseline rule must be fixed before evaluating these 50 labels; do not tune on the labeled sample.

## Stage 6: complexity-based routing

Use only the separate 100-question tuning split to define and calibrate question-complexity features and route thresholds. Candidate deterministic features should be recorded per question (for example, token count, number of explicit entities, and bridge/comparison structure indicators); freeze the feature definition before evaluating the 300-question test split. Do not route on retrieval-score entropy or on any evaluation-set outcomes.

The routing rule chooses among the four fixed, benchmarked index settings using the calibrated complexity rule. Store the chosen route and the complexity features for every question. Compare complexity-based routing with each fixed setting on identical evaluation questions using selected-index retrieval p95 latency (excluding hosted answer-generation latency) and Stage 5 faithfulness. Report the latency-versus-faithfulness points and paired bootstrap intervals. Keep a fixed baseline if the router does not improve the measured trade-off.

Any generated answer needed to tune or evaluate a route must have its own prompt hash and be covered by a no-call plan and explicit quota cap. Reuse a cached answer only when its complete prompt and generation settings match. Do not call the 100 tuning questions part of the 300 evaluation set.

## Report generation (`step8-plan`, `step8-report`)

The final report uses the completed Steps 1–6 outputs. It includes the fixed-index answer comparison, passage-order analysis, human-checked faithfulness-verifier metrics, and the complexity-based routing evaluation.

## Commands and safety

Each stage should have a plan command that reports inputs, exact uncached API calls (if any), output paths, and quota requirements without making calls. Each run command requires an explicit API-call cap. Local-only scoring and analysis commands must never call a hosted model. Record stage evidence and test results in `VERIFICATION_LOG.md`; derive README numbers and plots from saved CSVs.

## Dependencies between stages

```text
Finish and verify Step 3
        |
        +--> Step 4 passage-order generations
        |
        +--> Step 5 NLI verifier --> user labels --> verifier evaluation
                                      |
                                      +--> Complexity-based routing --> Report generation (`step8-plan`, `step8-report`)
```

Local schemas, deterministic transformations, plan commands, and tests can be implemented before the remaining Step 3 Gemini calls. Final evaluation claims must wait for complete inputs and required human labels.
