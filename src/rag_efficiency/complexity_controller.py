from __future__ import annotations

import csv
import hashlib
import json
import re
from contextlib import closing
from pathlib import Path
from typing import Any

from .claim_verifier import is_abstention, split_claims
from .generation import (
    FAMILIES,
    _cache_path,
    _cached,
    _make_prompt,
    _open_cache,
    answer_scores,
)
from .gemini_jobs import run_gemini_prompt_map
from .index_benchmark import _build_index
from .position_bias import _prompt_hash


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    fields = fields or (list(rows[0]) if rows else [])
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def complexity_features(question: str) -> dict[str, int]:
    tokens = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", question)
    proper_spans = list(re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", question))
    entity_count = len(proper_spans)
    if proper_spans and proper_spans[0].start() == len(question) - len(question.lstrip()):
        # Sentence-initial capitalization alone is not evidence of an entity.
        entity_count -= 1
    comparison = int(bool(re.search(
        r"\b(both|same|different|compared|versus|before|after|older|younger|earlier|later|another|other)\b",
        question, flags=re.IGNORECASE,
    )))
    conjunction = bool(re.search(r"\b(and|or|also)\b", question, flags=re.IGNORECASE))
    bridge = int((entity_count >= 2 and conjunction) or comparison)
    length = int(len(tokens) >= 18)
    multiple_entities = int(entity_count >= 2)
    score = length + multiple_entities + bridge + comparison
    return {
        "token_count": len(tokens), "entity_span_count": max(0, entity_count),
        "long_question": length, "bridge_or_comparison": bridge,
        "comparison_cue": comparison, "complexity_score": score,
    }


def _build_tuning_manifest(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    processed = root / config["artifacts"]["processed_dir"]
    results = root / config["artifacts"]["results_dir"]
    questions = _read_jsonl(processed / "tuning_questions.jsonl")
    corpus = _read_jsonl(processed / "corpus.jsonl")
    vectors = np.load(processed / "passage_embeddings.npy", mmap_mode="r", allow_pickle=False)
    if len(corpus) != vectors.shape[0]:
        raise ValueError("Corpus and passage embeddings do not align")
    with (results / "index_benchmark_summary.csv").open("r", encoding="utf-8", newline="") as handle:
        selected = [row for row in csv.DictReader(handle)
                    if row["selected_for_rag"] == "True" and row["family"] in FAMILIES]
    by_family = {row["family"]: row for row in selected}
    if set(by_family) != set(FAMILIES):
        raise ValueError("Step 2 must provide one selected index for each family")
    embed_cfg = config["embeddings"]
    torch.set_num_threads(int(embed_cfg["torch_num_threads"]))
    encoder = SentenceTransformer(embed_cfg["model"], device="cpu")
    query_vectors = encoder.encode(
        [str(row["question"]) for row in questions],
        batch_size=int(embed_cfg["batch_size"]), show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=bool(embed_cfg["normalize"]),
    ).astype(np.float32, copy=False)
    faiss.omp_set_num_threads(int(config["index"]["num_threads"]))
    top_k = int(config["index"]["top_k"])
    manifest: list[dict[str, Any]] = []
    for family in FAMILIES:
        setting_row = by_family[family]
        index, _ = _build_index(family, json.loads(setting_row["settings_json"]), vectors)
        _, ids = index.search(query_vectors, top_k)
        for qindex, question in enumerate(questions):
            passages = [corpus[int(pid)] for pid in ids[qindex] if int(pid) >= 0]
            prompt = _make_prompt(str(question["question"]), passages)
            manifest.append({
                "question_id": str(question["id"]),
                "question": question["question"],
                "gold_answer": question["answer"],
                "index_family": family,
                "index_setting_id": setting_row["setting_id"],
                **complexity_features(str(question["question"])),
                "retrieved_passages_json": json.dumps(passages, ensure_ascii=False),
                "prompt_hash": _prompt_hash(config, prompt),
                "prompt": prompt,
            })
    return manifest


def plan_step6(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    results = root / config["artifacts"]["results_dir"]
    manifest = _build_tuning_manifest(config, root)
    manifest_path = results / "step6_tuning_manifest.csv"
    fields = list(manifest[0]) if manifest else []
    _write_csv(manifest_path, manifest, fields)
    hashes = {row["prompt_hash"]: row["prompt"] for row in manifest}
    with closing(_open_cache(_cache_path(config, root))) as connection:
        cached = sum(_cached(connection, digest) is not None for digest in hashes)
    step3 = _read_csv(results / "rag_answers_raw.csv") if (results / "rag_answers_raw.csv").exists() else []
    step4 = _read_csv(results / "step4_position_answers.csv") if (results / "step4_position_answers.csv").exists() else []
    step5 = _read_csv(results / "step5_answer_scores.csv") if (results / "step5_answer_scores.csv").exists() else []
    step5_labels = _read_csv(results / "step5_label_evaluation_rows.csv") if (results / "step5_label_evaluation_rows.csv").exists() else []
    expected_q = int(config["data"]["eval_questions"])
    prerequisite_ready = (
        len(step3) == expected_q * 4 and len(step4) == expected_q * 8
        and len(step5) == expected_q * 12
        and len(step5_labels) == int(config["labeling"]["step5_sample_size"])
    )
    return {
        "tuning_questions": len({row["question_id"] for row in manifest}),
        "result_rows": len(manifest), "unique_prompt_hashes": len(hashes),
        "cached_prompt_hashes": cached, "uncached_api_calls": len(hashes) - cached,
        "prerequisites_ready": prerequisite_ready,
        "manifest_csv": str(manifest_path), "api_calls_made": 0,
    }


def run_step6_tuning(config: dict[str, Any], max_api_calls: int,
                     root: Path = Path(".")) -> dict[str, Any]:
    import datetime

    root = root.resolve()
    plan = plan_step6(config, root)
    if not plan["prerequisites_ready"]:
        raise RuntimeError("Step 6 tuning generation requires complete Step 3, Step 4, and Step 5 outputs")
    manifest = _read_csv(Path(plan["manifest_csv"]))
    prompt_map = {row["prompt_hash"]: row["prompt"] for row in manifest}
    run = run_gemini_prompt_map(config, root, prompt_map, max_api_calls, "Step 6 tuning")
    output: list[dict[str, Any]] = []
    with closing(_open_cache(_cache_path(config, root))) as connection:
        for row in manifest:
            cached = connection.execute(
                "SELECT answer, model_id, created_at FROM responses WHERE prompt_hash = ?", (row["prompt_hash"],)
            ).fetchone()
            if cached is None:
                continue
            exact, f1 = answer_scores(str(cached[0]), row["gold_answer"])
            output.append({**{key: row[key] for key in row if key != "prompt"},
                           "answer": str(cached[0]), "exact_match": exact, "token_f1": f1,
                           "model_id": str(cached[1]), "run_date": str(cached[2])})
    output_path = root / config["artifacts"]["results_dir"] / "step6_tuning_raw.csv"
    _write_csv(output_path, output)
    return {**run, "rows_written": len(output), "expected_rows": len(manifest),
            "answers_csv": str(output_path), "run_date": datetime.date.today().isoformat()}


def score_step6_tuning(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = root.resolve()
    results = root / config["artifacts"]["results_dir"]
    rows = _read_csv(results / "step6_tuning_raw.csv")
    expected = int(config["data"]["tuning_questions"]) * 4
    if len(rows) != expected:
        raise RuntimeError(f"Step 6 NLI scoring requires {expected} generated tuning rows; found {len(rows)}")
    nli_cfg = config["nli"]
    torch.set_num_threads(int(nli_cfg.get("torch_num_threads", 4)))
    tokenizer = AutoTokenizer.from_pretrained(nli_cfg["model"], revision=nli_cfg.get("revision", "main"))
    model = AutoModelForSequenceClassification.from_pretrained(
        nli_cfg["model"], revision=nli_cfg.get("revision", "main")
    ).to("cpu")
    model.eval()
    resolved_revision = str(getattr(model.config, "_commit_hash", None) or nli_cfg.get("revision", "main"))
    id2label = {int(key): str(value).casefold() for key, value in model.config.id2label.items()}
    indexes = {name: next(index for index, value in id2label.items() if name in value)
               for name in ("contradiction", "entailment", "neutral")}
    threshold = float(nli_cfg["entailment_threshold"])
    batch_size = int(nli_cfg["batch_size"])
    max_length = int(nli_cfg.get("max_length", 512))
    output: list[dict[str, Any]] = []
    for row in rows:
        claims = split_claims(row["answer"])
        passages = json.loads(row["retrieved_passages_json"])
        pairs = [(claim, f"{passage['title']}\n{passage['text']}")
                 for claim in claims for passage in passages]
        entailment_by_claim = [0.0] * len(claims)
        for offset in range(0, len(pairs), batch_size):
            batch = pairs[offset:offset + batch_size]
            encoded = tokenizer([pair[1] for pair in batch], [pair[0] for pair in batch],
                                padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            with torch.inference_mode():
                scores = torch.softmax(model(**encoded).logits, dim=-1).cpu().tolist()
            for local, values in enumerate(scores):
                claim_index = (offset + local) // max(1, len(passages))
                entailment_by_claim[claim_index] = max(entailment_by_claim[claim_index],
                                                       float(values[indexes["entailment"]]))
        faithful = is_abstention(row["answer"]) or (bool(claims) and all(value >= threshold for value in entailment_by_claim))
        output.append({
            "question_id": row["question_id"], "question": row["question"],
            "complexity_score": int(row["complexity_score"]),
            "index_family": row["index_family"], "faithful": str(faithful).lower(),
            "claim_count": len(claims), "unsupported_claim_count": sum(value < threshold for value in entailment_by_claim),
            "model_id": row["model_id"],
            "nli_model_id": nli_cfg["model"], "nli_model_revision": resolved_revision,
            "entailment_threshold": threshold,
        })
    output_path = results / "step6_tuning_faithfulness.csv"
    _write_csv(output_path, output)
    return {"rows_scored": len(output), "model_id": nli_cfg["model"],
            "faithfulness_csv": str(output_path)}


def _latencies(config: dict[str, Any], root: Path) -> dict[str, float]:
    rows = _read_csv(root / config["artifacts"]["results_dir"] / "index_benchmark_summary.csv")
    chosen = {row["family"]: float(row["p95_latency_ms"]) for row in rows
              if row["selected_for_rag"] == "True" and row["family"] in FAMILIES}
    if set(chosen) != set(FAMILIES):
        raise ValueError("Selected p95 retrieval latency is missing for one or more families")
    return chosen


def fit_step6_controller(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    import numpy as np

    root = root.resolve()
    results = root / config["artifacts"]["results_dir"]
    tuning = _read_csv(results / "step6_tuning_faithfulness.csv")
    expected = int(config["data"]["tuning_questions"]) * 4
    if len(tuning) != expected:
        raise RuntimeError(f"Controller fit requires {expected} tuning scores; found {len(tuning)}")
    tuning_ids = {str(row["id"]) for row in _read_jsonl(
        root / config["artifacts"]["processed_dir"] / "tuning_questions.jsonl")}
    expected_pairs = {(qid, family) for qid in tuning_ids for family in FAMILIES}
    if {(row["question_id"], row["index_family"]) for row in tuning} != expected_pairs:
        raise ValueError("Tuning scores do not contain exactly one row for each tuning question and family")
    nli_revisions = {row["nli_model_revision"] for row in tuning}
    if (len({row["model_id"] for row in tuning}) != 1
            or len({row["nli_model_id"] for row in tuning}) != 1 or len(nli_revisions) != 1):
        raise ValueError("Tuning answers mix generation or NLI model IDs")
    qfeatures: dict[str, int] = {}
    for row in tuning:
        qfeatures[row["question_id"]] = int(row["complexity_score"])
    by_pair = {(row["question_id"], row["index_family"]): row for row in tuning}
    if len(by_pair) != expected:
        raise ValueError("Tuning scores contain duplicate question-family rows")
    latency = _latencies(config, root)
    fixed_faith = {
        family: float(np.mean([row["faithful"].casefold() == "true" for row in tuning
                              if row["index_family"] == family]))
        for family in FAMILIES
    }
    reference = max(fixed_faith.values())
    tolerance = float(config["controller"]["faithfulness_tolerance"])
    candidates: list[dict[str, Any]] = []
    thresholds = range(0, max(qfeatures.values(), default=0) + 2)
    for low_family in FAMILIES:
        for high_family in FAMILIES:
            for threshold in thresholds:
                selected = []
                for qid, score in qfeatures.items():
                    family = high_family if score >= threshold else low_family
                    row = by_pair[(qid, family)]
                    selected.append((row["faithful"].casefold() == "true", latency[family]))
                faith = float(np.mean([item[0] for item in selected]))
                mean_latency = float(np.mean([item[1] for item in selected]))
                candidates.append({"low_complexity_family": low_family, "high_complexity_family": high_family,
                                   "threshold": threshold, "faithfulness": faith,
                                   "mean_retrieval_p95_latency_ms": mean_latency,
                                   "feasible": faith >= reference - tolerance})
    feasible = [item for item in candidates if item["feasible"]]
    chosen = min(feasible, key=lambda item: (
        item["mean_retrieval_p95_latency_ms"], -item["faithfulness"],
        item["low_complexity_family"], item["high_complexity_family"], item["threshold"],
    ))
    policy = {
        "criterion": "question_complexity",
        "features": ["token_count", "entity_span_count", "bridge_or_comparison", "comparison_cue"],
        "complexity_score": "long_question + multiple_entities + bridge_or_comparison + comparison_cue",
        "route_rule": "score >= threshold -> high_complexity_family, else low_complexity_family",
        "threshold": int(chosen["threshold"]),
        "low_complexity_family": chosen["low_complexity_family"],
        "high_complexity_family": chosen["high_complexity_family"],
        "tuning_questions": len(qfeatures), "fixed_faithfulness": fixed_faith,
        "reference_best_fixed_faithfulness": reference, "faithfulness_tolerance": tolerance,
        "tuning_faithfulness": chosen["faithfulness"],
        "tuning_mean_retrieval_p95_latency_ms": chosen["mean_retrieval_p95_latency_ms"],
        "latency_by_family_p95_ms": latency,
        "generation_model_id": str(config["generation"]["model_id"]),
        "nli_model_id": str(config["nli"]["model"]),
        "nli_model_revision": next(iter(nli_revisions)),
        "nli_entailment_threshold": float(config["nli"]["entailment_threshold"]),
    }
    policy_path = results / "step6_controller_policy.json"
    policy_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    _write_csv(results / "step6_controller_candidates.csv", candidates)
    return {"policy": policy, "policy_json": str(policy_path),
            "candidate_policies": len(candidates), "api_calls_made": 0}


def _bootstrap_mean(values: list[float], seed: int, replicates: int = 10_000) -> tuple[float, float]:
    import numpy as np
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(data, size=(replicates, len(data)), replace=True).mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return float(low), float(high)


def evaluate_step6_controller(config: dict[str, Any], root: Path = Path("."),
                              bootstrap_replicates: int = 10_000) -> dict[str, Any]:
    import numpy as np

    root = root.resolve()
    results = root / config["artifacts"]["results_dir"]
    policy = json.loads((results / "step6_controller_policy.json").read_text(encoding="utf-8"))
    answers = _read_csv(results / "rag_answers_raw.csv")
    verifier = _read_csv(results / "step5_answer_scores.csv")
    expected = int(config["data"]["eval_questions"])
    family_rows = [row for row in answers if row["index_family"] in FAMILIES]
    if len(family_rows) != expected * 4:
        raise RuntimeError("Step 6 evaluation requires complete Step 3 answers")
    if len({(row["question_id"], row["index_family"]) for row in family_rows}) != expected * 4:
        raise ValueError("Step 6 fixed conditions contain duplicate question-family rows")
    faithful_by_id = {row["input_id"]: row["faithful"] == "true" for row in verifier if row["stage"] == "step3"}
    if len(faithful_by_id) != expected * 4:
        raise RuntimeError("Step 6 evaluation requires NLI faithfulness scores for all Step 3 rows")
    question_map: dict[str, str] = {}
    for row in family_rows:
        question_map[row["question_id"]] = row["question"]
    complexity = {qid: complexity_features(question) for qid, question in question_map.items()}
    latency = _latencies(config, root)
    original_by_pair = {(row["question_id"], row["index_family"]): row for row in family_rows}
    per_question: list[dict[str, Any]] = []
    for qid in sorted(question_map):
        feats = complexity[qid]
        route = policy["high_complexity_family"] if feats["complexity_score"] >= int(policy["threshold"]) else policy["low_complexity_family"]
        route_id = f"step3:{qid}:{route}"
        item = {"question_id": qid, "question": question_map[qid], **feats,
                "controller_family": route, "controller_faithful": str(faithful_by_id[route_id]).lower(),
                "controller_retrieval_p95_latency_ms": latency[route]}
        for family in FAMILIES:
            item[f"{family}_faithful"] = str(faithful_by_id[f"step3:{qid}:{family}"]).lower()
            item[f"{family}_retrieval_p95_latency_ms"] = latency[family]
        per_question.append(item)
    fixed_faith_map = {family: [float(row[f"{family}_faithful"] == "true") for row in per_question]
                       for family in FAMILIES}
    controller_faith = [float(row["controller_faithful"] == "true") for row in per_question]
    controller_latency = [float(row["controller_retrieval_p95_latency_ms"]) for row in per_question]
    seed = int(config["project"]["seed"]) + 601
    out_rows: list[dict[str, Any]] = []
    all_policies = {"complexity_controller": controller_faith, **fixed_faith_map}
    for number, (name, values) in enumerate(all_policies.items()):
        latency_values = (controller_latency if name == "complexity_controller"
                          else [latency[name]] * len(per_question))
        faith_low, faith_high = _bootstrap_mean(values, seed + number, bootstrap_replicates)
        latency_low, latency_high = _bootstrap_mean(latency_values, seed + 20 + number, bootstrap_replicates)
        delta_flat = list(np.asarray(values) - np.asarray(fixed_faith_map["flat"]))
        delta_control = list(np.asarray(controller_faith) - np.asarray(values))
        flat_low, flat_high = _bootstrap_mean(delta_flat, seed + 40 + number, bootstrap_replicates)
        control_low, control_high = _bootstrap_mean(delta_control, seed + 60 + number, bootstrap_replicates)
        out_rows.append({
            "policy": name, "questions": len(per_question),
            "faithfulness": float(np.mean(values)), "faithfulness_ci_low": faith_low,
            "faithfulness_ci_high": faith_high,
            "mean_retrieval_p95_latency_ms": float(np.mean(latency_values)),
            "latency_ci_low": latency_low, "latency_ci_high": latency_high,
            "paired_faithfulness_delta_vs_flat": float(np.mean(delta_flat)),
            "delta_vs_flat_ci_low": flat_low, "delta_vs_flat_ci_high": flat_high,
            "controller_delta_vs_policy": float(np.mean(delta_control)),
            "controller_delta_ci_low": control_low, "controller_delta_ci_high": control_high,
            "generation_model_id": policy["generation_model_id"],
            "nli_model_id": policy["nli_model_id"],
        })
    per_path = results / "step6_controller_eval_rows.csv"
    summary_path = results / "step6_controller_summary.csv"
    _write_csv(per_path, per_question)
    _write_csv(summary_path, out_rows)
    return {"questions": len(per_question), "policy_count": len(out_rows),
            "evaluation_rows_csv": str(per_path), "summary_csv": str(summary_path),
            "bootstrap_replicates": bootstrap_replicates}
