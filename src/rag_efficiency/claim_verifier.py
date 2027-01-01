from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sqlite3
import os
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

from .generation import normalize_answer


LABEL_SHEET_RUBRIC = (
    "supported: the passages contain the facts the answer states",
    "unsupported: the answer states anything the passages do not show, even if it is true in real life; "
    "if one of several claims is unsupported, label the whole answer unsupported",
    "judge only from the passages",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def split_claims(answer: str) -> list[str]:
    text = " ".join(str(answer).strip().split())
    if is_abstention(text):
        return []
    claims = [part.strip(" \t\r\n-•") for part in re.split(r"(?<=[.!?])\s+|;\s+", text) if part.strip()]
    return claims or ([text] if text else [])


def is_abstention(answer: str) -> bool:
    normalized = normalize_answer(answer)
    return normalized in {
        "not enough information", "insufficient information", "unknown", "cannot be determined"
    }


def _all_answer_rows(root: Path, config: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    results = root / config["artifacts"]["results_dir"]
    step3_path = results / "rag_answers_raw.csv"
    step4_path = results / "step4_position_answers.csv"
    step3 = _read_csv(step3_path) if step3_path.exists() else []
    step4 = _read_csv(step4_path) if step4_path.exists() else []
    expected_questions = int(config["data"]["eval_questions"])
    eval_path = root / config["artifacts"]["processed_dir"] / "eval_questions.jsonl"
    eval_ids = {str(row["id"]) for row in _read_jsonl(eval_path)} if eval_path.exists() else set()
    expected_step3 = {(qid, family) for qid in eval_ids for family in ("flat", "ivf", "hnsw", "pq")}
    expected_step4 = {(qid, condition) for qid in eval_ids for condition in
                      ("original", "random_1", "random_2", "random_3", "random_4", "random_5", "gold_first", "gold_last")}
    step3_complete = (
        len(step3) == expected_questions * 4
        and {(row["question_id"], row["index_family"]) for row in step3} == expected_step3
    )
    step4_complete = (
        len(step4) == expected_questions * 8
        and {(row["question_id"], row["condition"]) for row in step4} == expected_step4
    )
    model_ids = {row.get("model_id", "") for row in [*step3, *step4]}
    if model_ids and (len(model_ids) != 1 or "" in model_ids):
        raise ValueError(f"Step 3/4 answers contain mixed or missing model IDs: {sorted(model_ids)}")
    result: list[dict[str, Any]] = []
    for row in step3:
        result.append({
            "input_id": f"step3:{row['question_id']}:{row['index_family']}",
            "stage": "step3", "question_id": row["question_id"], "condition": row["index_family"],
            "question": row["question"], "answer": row["answer"],
            "retrieved_passages_json": row["retrieved_passages_json"],
            "model_id": row["model_id"], "run_date": row["run_date"],
        })
    for row in step4:
        question_text = row.get("question", "")
        if not question_text:
            # The question text is available from the Step 3 Flat row for the same ID.
            source = next((item for item in step3 if item["question_id"] == row["question_id"]), None)
            question_text = "" if source is None else source["question"]
        result.append({
            "input_id": f"step4:{row['question_id']}:{row['condition']}",
            "stage": "step4", "question_id": row["question_id"], "condition": row["condition"],
            "question": question_text, "answer": row["answer"],
            "retrieved_passages_json": row["retrieved_passages_json"],
            "model_id": row["model_id"], "run_date": row["run_date"],
        })
    return result, step3_complete and step4_complete


def plan_step5(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    answers, ready = _all_answer_rows(root, config)
    claims = sum(len(split_claims(row["answer"])) for row in answers)
    pairs = 0
    for row in answers:
        claims_for_answer = len(split_claims(row["answer"]))
        passages = json.loads(row["retrieved_passages_json"])
        pairs += claims_for_answer * len(passages)
    return {
        "answers_available": len(answers),
        "answers_expected": int(config["data"]["eval_questions"]) * 12,
        "claims_estimated": claims,
        "nli_pairs_estimated": pairs,
        "answer_claim_threshold": float(config["nli"]["entailment_threshold"]),
        "model_id": config["nli"]["model"],
        "ready_for_run": ready,
        "api_calls_made": 0,
    }


def _entailment_label_index(model: Any) -> int:
    labels = getattr(model.config, "id2label", {}) or {}
    for key, value in labels.items():
        if "entail" in str(value).casefold():
            return int(key)
    raise ValueError(f"NLI model has no entailment label in id2label: {labels}")


def run_step5(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = root.resolve()
    answers, ready = _all_answer_rows(root, config)
    if not ready:
        raise RuntimeError("Step 5 requires complete Step 3 and Step 4 answer files")
    nli_cfg = config["nli"]
    model_id = str(nli_cfg["model"])
    revision = str(nli_cfg.get("revision", "main"))
    batch_size = int(nli_cfg["batch_size"])
    max_length = int(nli_cfg.get("max_length", 512))
    threshold = float(nli_cfg["entailment_threshold"])
    torch.set_num_threads(int(nli_cfg.get("torch_num_threads", 4)))
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).to("cpu")
    model.eval()
    resolved_revision = str(getattr(model.config, "_commit_hash", None) or revision)
    entailment_index = _entailment_label_index(model)
    id2label = {int(key): str(value).casefold() for key, value in model.config.id2label.items()}
    label_indices = {label: next(index for index, text in id2label.items() if label in text)
                     for label in ("contradiction", "entailment", "neutral")}

    prepared: list[dict[str, Any]] = []
    pairs: list[tuple[int, int, str, str, str, str]] = []
    for answer_index, row in enumerate(answers):
        passages = json.loads(row["retrieved_passages_json"])
        claims = split_claims(row["answer"])
        prepared.append({**row, "claims": claims, "passages": passages})
        for claim_index, claim in enumerate(claims):
            for passage in passages:
                premise = f"{passage['title']}\n{passage['text']}"
                cache_key = hashlib.sha256(json.dumps({
                    "input_id": row["input_id"], "claim_index": claim_index,
                    "claim": claim, "passage_id": passage["id"], "model_id": model_id,
                    "model_revision": resolved_revision, "threshold": threshold,
                    "max_length": max_length,
                }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
                pairs.append((answer_index, claim_index, str(passage["id"]), str(passage["title"]), premise, cache_key))

    cache_path = root / config["artifacts"]["results_dir"] / "cache" / "nli_claim_scores.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_path)) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS scores ("
                           "cache_key TEXT PRIMARY KEY, p_contradiction REAL NOT NULL, "
                           "p_entailment REAL NOT NULL, p_neutral REAL NOT NULL)")
        connection.commit()
        cached_pairs = {str(row[0]): (float(row[1]), float(row[2]), float(row[3]))
                        for row in connection.execute("SELECT cache_key, p_contradiction, p_entailment, p_neutral FROM scores")}
    pending = [pair for pair in pairs if pair[5] not in cached_pairs]
    probabilities: dict[tuple[int, int], list[tuple[float, float, float, str, str]]] = {}
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        claims_text = [prepared[a]["claims"][c] for a, c, *_ in batch]
        premises = [item[4] for item in batch]
        encoded = tokenizer(premises, claims_text, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        with closing(sqlite3.connect(cache_path)) as connection:
            for pair, scores in zip(batch, probs):
                key = pair[5]
                values = (float(scores[label_indices["contradiction"]]),
                          float(scores[entailment_index]),
                          float(scores[label_indices["neutral"]]))
                cached_pairs[key] = values
                connection.execute("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?)", (key, *values))
            connection.commit()
        completed = min(offset + len(batch), len(pending))
        print(f"NLI claim-passage pairs scored: {len(pairs) - len(pending) + completed}/{len(pairs)}", flush=True)

    claim_scores: list[dict[str, Any]] = []
    for answer_index, claim_index, passage_id, title, _premise, key in pairs:
        p_contra, p_entail, p_neutral = cached_pairs[key]
        predicted = max(((p_contra, "contradiction"), (p_entail, "entailment"), (p_neutral, "neutral")))[1]
        probabilities.setdefault((answer_index, claim_index), []).append(
            (p_contra, p_entail, p_neutral, passage_id, title)
        )
        claim_scores.append({
            "input_id": prepared[answer_index]["input_id"],
            "claim_index": claim_index,
            "claim": prepared[answer_index]["claims"][claim_index],
            "passage_id": passage_id,
            "passage_title": title,
            "p_contradiction": p_contra,
            "p_entailment": p_entail,
            "p_neutral": p_neutral,
            "predicted_label": predicted,
            "entailment_threshold": threshold,
            "entails_claim": str(p_entail >= threshold).lower(),
            "model_id": model_id,
            "model_revision": resolved_revision,
        })

    answer_scores: list[dict[str, Any]] = []
    for answer_index, item in enumerate(prepared):
        supported_count = 0
        unsupported_count = 0
        for claim_index, claim in enumerate(item["claims"]):
            values = probabilities.get((answer_index, claim_index), [])
            best = max(values, key=lambda value: value[1]) if values else None
            if best and best[1] >= threshold:
                supported_count += 1
            else:
                unsupported_count += 1
        abstained = is_abstention(item["answer"])
        answer_scores.append({
            "input_id": item["input_id"], "stage": item["stage"],
            "question_id": item["question_id"], "condition": item["condition"],
            "question": item["question"], "answer": item["answer"],
            "retrieved_passages_json": item["retrieved_passages_json"],
            "claim_count": len(item["claims"]), "supported_claim_count": supported_count,
            "unsupported_claim_count": unsupported_count, "abstained": str(abstained).lower(),
            "faithful": str(abstained or (bool(item["claims"]) and unsupported_count == 0)).lower(),
            "model_id": model_id, "model_revision": resolved_revision,
            "entailment_threshold": threshold, "run_date": item["run_date"],
        })

    results_dir = root / config["artifacts"]["results_dir"]
    claim_path = results_dir / "step5_claim_scores.csv"
    answer_path = results_dir / "step5_answer_scores.csv"
    claim_fields = list(claim_scores[0]) if claim_scores else ["input_id", "claim_index", "claim"]
    answer_fields = list(answer_scores[0]) if answer_scores else ["input_id", "faithful"]
    _atomic_csv(claim_path, claim_scores, claim_fields)
    _atomic_csv(answer_path, answer_scores, answer_fields)
    manifest = {
        "model_id": model_id,
        "model_revision": resolved_revision,
        "entailment_threshold": threshold,
        "answers": len(answer_scores),
        "claims": sum(len(split_claims(row["answer"])) for row in answers),
        "nli_pairs": len(claim_scores),
        "cached_nli_pairs_reused": len(pairs) - len(pending),
        "nli_pair_cache": str(cache_path),
        "claim_scores_csv": str(claim_path),
        "answer_scores_csv": str(answer_path),
    }
    (results_dir / "step5_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def prepare_label_sheet1(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    source_path = results_dir / "rag_answers_raw.csv"
    rows = _read_csv(source_path)
    expected = int(config["data"]["eval_questions"]) * 4
    if len(rows) != expected:
        raise RuntimeError(f"Label Sheet 1 requires complete Step 3 data ({expected} rows); found {len(rows)}")
    size = int(config["labeling"]["step5_sample_size"])
    seed = int(config["project"]["seed"])
    if size > len(rows):
        raise ValueError("Label sample size exceeds the available answer count")
    sample = random.Random(seed).sample(rows, size)
    output: list[dict[str, Any]] = [
        {"row_type": "rubric", "sample_id": "", "question_id": "", "question": "",
         "retrieved_passages_json": "", "answer": "", "label": "", "rubric": text}
        for text in LABEL_SHEET_RUBRIC
    ]
    for row in sample:
        sample_id = f"step3:{row['question_id']}:{row['index_family']}"
        output.append({
            "row_type": "answer", "sample_id": sample_id,
            "question_id": row["question_id"], "question": row["question"],
            "retrieved_passages_json": row["retrieved_passages_json"],
            "answer": row["answer"], "label": "", "rubric": "",
        })
    path = results_dir / "LABEL_SHEET_1.csv"
    _atomic_csv(path, output, ["row_type", "sample_id", "question_id", "question",
                               "retrieved_passages_json", "answer", "label", "rubric"])
    return {"rows_for_labeling": size, "rubric_rows": len(LABEL_SHEET_RUBRIC), "sheet_csv": str(path)}


def _binary_metrics(predictions: list[bool], labels: list[bool]) -> dict[str, float | int]:
    tp = sum(p and y for p, y in zip(predictions, labels))
    fp = sum(p and not y for p, y in zip(predictions, labels))
    fn = sum(not p and y for p, y in zip(predictions, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(labels), "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def label_step5_with_groq(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    """Create separate machine labels for the Step 5 sample using configured Groq model."""
    import requests
    from dotenv import load_dotenv

    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    sheet = _read_csv(results_dir / "LABEL_SHEET_1.csv")
    answers = [row for row in sheet if row["row_type"] == "answer"]
    groq = config["labeling"]["groq"]
    key_name = str(groq["api_key_env"])
    load_dotenv(root / ".env", override=False)
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"Set {key_name} in the local .env file before Groq labeling")
    url = str(groq["base_url"]).rstrip("/") + "/chat/completions"
    model_id = str(groq["model_id"])
    interval = 60.0 / int(groq["target_rpm"])
    output: list[dict[str, Any]] = []
    for number, row in enumerate(answers):
        passages = json.loads(row["retrieved_passages_json"])
        prompt = (
            "Judge whether the answer is fully supported by the supplied passages only. "
            "Use label supported only when every factual claim in the answer is supported; "
            "otherwise use unsupported. Return only JSON: {\"label\":\"supported|unsupported\"}.\n\n"
            f"Question: {row['question']}\nAnswer: {row['answer']}\nPassages: "
            + json.dumps(passages, ensure_ascii=False)
        )
        started = time.monotonic()
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model_id, "temperature": 0,
                  "max_tokens": max(512, int(groq["max_output_tokens"])),
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=90,
        )
        response.raise_for_status()
        raw = str(response.json()["choices"][0]["message"]["content"])
        match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {}
        label = str(parsed.get("label", "")).strip().casefold()
        if label not in {"supported", "unsupported"}:
            raise ValueError(f"Groq returned an invalid label for {row['sample_id']}: {raw}")
        output.append({**row, "label": label, "label_source": f"Groq:{model_id}", "raw_label_response": raw})
        remaining_pause = interval - (time.monotonic() - started)
        if number + 1 < len(answers) and remaining_pause > 0:
            time.sleep(remaining_pause)
    output_path = results_dir / "LABEL_SHEET_1_GROQ.csv"
    fields = list(output[0]) if output else list(sheet[0]) + ["label_source", "raw_label_response"]
    _atomic_csv(output_path, output, fields)
    return {"rows_labeled": len(output), "model_id": model_id, "labels_csv": str(output_path)}


def label_step5_with_gemini(config: dict[str, Any], max_api_calls: int = 20,
                            root: Path = Path(".")) -> dict[str, Any]:
    """Generate resumable machine reference labels with a capped Gemini batch."""
    import os
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    if max_api_calls < 0:
        raise ValueError("max_api_calls cannot be negative")
    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    sheet = _read_csv(results_dir / "LABEL_SHEET_1.csv")
    answers = [row for row in sheet if row["row_type"] == "answer"]
    output_path = results_dir / "LABEL_SHEET_1_GEMINI.csv"
    existing = _read_csv(output_path) if output_path.exists() else []
    by_id = {row["sample_id"]: row for row in existing}
    pending = [row for row in answers if row["sample_id"] not in by_id][:max_api_calls]
    model_id = "gemini-3.5-flash-lite"
    load_dotenv(root / ".env", override=False)
    api_key = os.environ.get(str(config["generation"]["api_key_env"]))
    if pending and not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in the local .env file before Gemini labeling")
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
        api_version=str(config["generation"].get("api_version", "v1beta")),
        timeout=120_000, retry_options=types.HttpRetryOptions(attempts=1))) if pending else None
    attempted = succeeded = 0
    errors: list[str] = []
    request_interval = 60.0 / float(config["generation"]["target_rpm"])
    try:
        for row in pending:
            started = time.monotonic()
            attempted += 1
            passages = json.loads(row["retrieved_passages_json"])
            prompt = (
                "Judge whether the answer is fully supported by the supplied passages only. "
                "Use supported only if every factual claim is supported; otherwise use unsupported. "
                "Return only JSON: {\"label\":\"supported|unsupported\"}.\n\n"
                f"Question: {row['question']}\nAnswer: {row['answer']}\nPassages: "
                + json.dumps(passages, ensure_ascii=False)
            )
            try:
                result = client.interactions.create(
                    model=model_id,
                    input=prompt,
                    generation_config={"temperature": 0, "max_output_tokens": 96},
                )
                raw = str(result.output_text or "")
                match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
                parsed = json.loads(match.group(0)) if match else {}
                label = str(parsed.get("label", "")).strip().casefold()
                if label not in {"supported", "unsupported"}:
                    raise ValueError("Invalid Gemini label response")
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status is None:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                errors.append(f"{type(exc).__name__}:{status}" if status is not None else type(exc).__name__)
                if status == 429:
                    break
            else:
                by_id[row["sample_id"]] = {**row, "label": label,
                                          "label_source": f"Gemini:{model_id}", "raw_label_response": raw}
                succeeded += 1
                _atomic_csv(output_path, list(by_id.values()), list(next(iter(by_id.values()))))
            if attempted < len(pending):
                pause = request_interval - (time.monotonic() - started)
                if pause > 0:
                    time.sleep(pause)
    finally:
        if client is not None:
            client.close()
    return {"model_id": model_id, "attempted_this_batch": attempted,
            "successful_this_batch": succeeded, "total_labels_cached": len(by_id),
            "remaining_labels": len(answers) - len(by_id), "error_types": errors,
            "labels_csv": str(output_path)}


def evaluate_step5_labels(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    human_sheet = _read_csv(results_dir / "LABEL_SHEET_1.csv")
    human_judged = [row for row in human_sheet if row["row_type"] == "answer" and row["label"].strip()]
    source = "human"
    sheet = human_sheet
    if not human_judged:
        gemini_path = results_dir / "LABEL_SHEET_1_GEMINI.csv"
        groq_path = results_dir / "LABEL_SHEET_1_GROQ.csv"
        if gemini_path.exists():
            sheet = _read_csv(gemini_path)
            source = "Gemini machine labels"
        elif groq_path.exists():
            sheet = _read_csv(groq_path)
            source = "Groq machine labels"
    scores = {row["input_id"]: row for row in _read_csv(results_dir / "step5_answer_scores.csv")}
    judged = [row for row in sheet if row["row_type"] == "answer" and row["label"].strip()]
    if not judged:
        raise ValueError("LABEL_SHEET_1.csv has no returned labels")
    labels: list[bool] = []
    verifier: list[bool] = []
    lexical: list[bool] = []
    threshold = float(config["labeling"]["token_overlap_threshold"])
    details: list[dict[str, Any]] = []
    for row in judged:
        label = row["label"].strip().casefold()
        if label not in {"supported", "unsupported"}:
            raise ValueError(f"Invalid human label {row['label']!r} for {row['sample_id']}")
        result = scores[row["sample_id"]]
        human_supported = label == "supported"
        model_supported = result["faithful"].casefold() == "true"
        passages = json.loads(row["retrieved_passages_json"])
        context_tokens = set(normalize_answer(" ".join(str(p["title"]) + " " + str(p["text"]) for p in passages)).split())
        answer_tokens = set(normalize_answer(row["answer"]).split())
        overlap = len(context_tokens & answer_tokens) / max(1, len(answer_tokens))
        overlap_supported = overlap >= threshold
        labels.append(human_supported)
        verifier.append(model_supported)
        lexical.append(overlap_supported)
        details.append({"sample_id": row["sample_id"], "reference_label": label, "label_source": source,
                        "nli_supported": model_supported, "token_overlap": overlap,
                        "token_overlap_supported": overlap_supported})
    detail_path = results_dir / "step5_label_evaluation_rows.csv"
    _atomic_csv(detail_path, details, list(details[0]))
    return {
        "nli_verifier": _binary_metrics(verifier, labels),
        "token_overlap_baseline": _binary_metrics(lexical, labels),
        "token_overlap_threshold": threshold,
        "labeled_rows": len(labels),
        "label_source": source,
        "details_csv": str(detail_path),
    }
