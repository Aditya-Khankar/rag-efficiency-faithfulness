from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import string
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from dotenv import load_dotenv

from .index_benchmark import _build_index


SYSTEM_INSTRUCTION = (
    "Answer the question using only the supplied passages. Give a short answer, "
    "usually a name, date, or phrase. If the passages do not contain enough "
    "evidence, answer 'not enough information'. Do not add explanation."
)
PROMPT_VERSION = "rag-grounded-answer-v1"
FAMILIES = ("flat", "ivf", "hnsw", "pq")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    fields = list(rows[0]) if rows else [
        "question_id", "question", "gold_answer", "index_family", "index_setting_id",
        "retrieved_passages_json", "answer", "exact_match", "token_f1", "prompt_hash",
        "model_id", "run_date",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_scores(prediction: str, gold: str) -> tuple[float, float]:
    predicted = normalize_answer(prediction)
    expected = normalize_answer(gold)
    exact_match = float(predicted == expected)
    predicted_tokens = predicted.split()
    expected_tokens = expected.split()
    if not predicted_tokens or not expected_tokens:
        return exact_match, float(predicted_tokens == expected_tokens)
    overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    if overlap == 0:
        return exact_match, 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(expected_tokens)
    return exact_match, 2 * precision * recall / (precision + recall)


def _eval_query_vectors(config: dict[str, Any], root: Path,
                        questions: list[dict[str, Any]]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    processed = root / config["artifacts"]["processed_dir"]
    texts = [str(row["question"]) for row in questions]
    digest = hashlib.sha256("\n".join(f"{row['id']}\t{text}" for row, text in zip(questions, texts)).encode()).hexdigest()
    vector_path = processed / "eval_query_embeddings.npy"
    manifest_path = processed / "eval_query_embedding_manifest.json"
    if vector_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        if manifest.get("digest") == digest and vectors.shape == (len(questions), 384):
            return np.asarray(vectors, dtype=np.float32)

    embed_cfg = config["embeddings"]
    model = SentenceTransformer(embed_cfg["model"], device="cpu")
    vectors = model.encode(
        texts,
        batch_size=int(embed_cfg["batch_size"]),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=bool(embed_cfg["normalize"]),
    ).astype(np.float32, copy=False)
    temporary = vector_path.with_suffix(".npy.partial")
    with temporary.open("wb") as handle:
        np.save(handle, vectors, allow_pickle=False)
    temporary.replace(vector_path)
    _atomic_json(manifest_path, {
        "digest": digest,
        "model": embed_cfg["model"],
        "rows": len(questions),
        "dimensions": int(vectors.shape[1]),
        "device": "cpu",
    })
    return vectors


def _make_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    context = "\n\n".join(
        f"[{rank}] {passage['title']}\n{passage['text']}"
        for rank, passage in enumerate(passages, start=1)
    )
    return (
        f"Question: {question}\n\n"
        f"Passages (ranked by retrieval score):\n{context}\n\n"
        "Answer with only the shortest answer supported by these passages."
    )


def _build_requests(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    processed = root / config["artifacts"]["processed_dir"]
    results = root / config["artifacts"]["results_dir"]
    questions = _read_jsonl(processed / "eval_questions.jsonl")
    corpus = _read_jsonl(processed / "corpus.jsonl")
    vectors = np.load(processed / "passage_embeddings.npy", mmap_mode="r", allow_pickle=False)
    with (results / "index_benchmark_summary.csv").open("r", encoding="utf-8", newline="") as handle:
        selected = [row for row in csv.DictReader(handle)
                    if row["selected_for_rag"] == "True" and row["family"] in FAMILIES]
    by_family = {row["family"]: row for row in selected}
    if set(by_family) != set(FAMILIES):
        raise ValueError("Step 2 must provide exactly one selected index for each family")
    if len(questions) != int(config["data"]["eval_questions"]):
        raise ValueError("Evaluation question count does not match the experiment config")
    if len(corpus) != vectors.shape[0]:
        raise ValueError("Corpus rows and passage embeddings do not align")

    query_vectors = _eval_query_vectors(config, root, questions)
    faiss.omp_set_num_threads(int(config["index"]["num_threads"]))
    top_k = int(config["index"]["top_k"])
    requests: list[dict[str, Any]] = []
    for family in FAMILIES:
        row = by_family[family]
        setting = json.loads(row["settings_json"])
        index, _ = _build_index(family, setting, vectors)
        _, result_ids = index.search(query_vectors, top_k)
        for query_idx, question in enumerate(questions):
            passage_ids = [int(item) for item in result_ids[query_idx] if int(item) >= 0]
            passages = [corpus[item] for item in passage_ids]
            prompt = _make_prompt(str(question["question"]), passages)
            digest_input = json.dumps({
                "prompt_version": PROMPT_VERSION,
                "model_id": config["generation"]["model_id"],
                "temperature": config["generation"]["temperature"],
                "max_output_tokens": config["generation"]["max_output_tokens"],
                "system_instruction": SYSTEM_INSTRUCTION,
                "prompt": prompt,
            }, sort_keys=True, ensure_ascii=False)
            prompt_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
            requests.append({
                "question": question,
                "index_family": family,
                "index_setting_id": row["setting_id"],
                "passages": passages,
                "prompt": prompt,
                "prompt_hash": prompt_hash,
            })
    return requests


def _cache_path(config: dict[str, Any], root: Path) -> Path:
    return root / config["artifacts"]["results_dir"] / "cache" / "gemini_interactions.sqlite3"


def _open_cache(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE IF NOT EXISTS responses ("
                       "prompt_hash TEXT PRIMARY KEY, model_id TEXT NOT NULL, "
                       "answer TEXT NOT NULL, interaction_id TEXT, created_at TEXT NOT NULL)")
    return connection


def _cached(connection: sqlite3.Connection, prompt_hash: str) -> tuple[str, str | None] | None:
    row = connection.execute(
        "SELECT answer, interaction_id FROM responses WHERE prompt_hash = ?", (prompt_hash,)
    ).fetchone()
    return None if row is None else (str(row[0]), None if row[1] is None else str(row[1]))


def _examples_path(config: dict[str, Any], root: Path) -> Path:
    return root / config["artifacts"]["results_dir"] / "step3_prompt_examples.txt"


def _write_prompt_examples(path: Path, requests: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    examples = requests[:5]
    with temporary.open("w", encoding="utf-8") as handle:
        for number, request in enumerate(examples, start=1):
            handle.write(f"EXAMPLE {number} — {request['index_family']} — {request['question']['id']}\n")
            handle.write(f"SYSTEM INSTRUCTION:\n{SYSTEM_INSTRUCTION}\n\nUSER INPUT:\n{request['prompt']}\n")
            handle.write("\n" + "=" * 80 + "\n\n")
    temporary.replace(path)


def plan_step3(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    requests = _build_requests(config, root)
    cache_path = _cache_path(config, root)
    prompt_hashes = {request["prompt_hash"] for request in requests}
    unique_requests = {request["prompt_hash"]: request for request in requests}
    approximate_input_tokens = [
        (len(SYSTEM_INSTRUCTION) + len(request["prompt"]) + 3) // 4
        for request in unique_requests.values()
    ]
    with closing(_open_cache(cache_path)) as connection:
        with connection:
            cached_count = sum(_cached(connection, prompt_hash) is not None for prompt_hash in prompt_hashes)
    examples_path = _examples_path(config, root)
    _write_prompt_examples(examples_path, requests)
    uncached_count = len(prompt_hashes) - cached_count
    return {
        "model_id": config["generation"]["model_id"],
        "questions": len({request["question"]["id"] for request in requests}),
        "index_families": list(FAMILIES),
        "result_rows": len(requests),
        "total_unique_prompts": len(prompt_hashes),
        "cached_prompts": cached_count,
        "uncached_api_calls": uncached_count,
        "approx_input_tokens_per_request_char_div_4": {
            "mean": round(float(np.mean(approximate_input_tokens)), 1) if approximate_input_tokens else 0,
            "max": max(approximate_input_tokens, default=0),
        },
        "prompt_examples": str(examples_path),
        "api_calls_made": 0,
    }


def analyze_step3(config: dict[str, Any], root: Path = Path("."),
                  bootstrap_replicates: int = 10_000) -> dict[str, Any]:
    """Summarize complete Step 3 answer quality and paired differences vs Flat."""
    import numpy as np

    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    answers_path = results_dir / "rag_answers_raw.csv"
    if not answers_path.exists():
        raise FileNotFoundError(f"Missing {answers_path}; run Step 3 first")
    with answers_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    expected_questions = int(config["data"]["eval_questions"])
    expected_pairs = {(qid, family) for qid in
                      {row["question_id"] for row in rows}
                      for family in FAMILIES}
    observed_pairs = [(row["question_id"], row["index_family"]) for row in rows]
    if len(rows) != expected_questions * len(FAMILIES):
        raise ValueError(
            f"Step 3 analysis requires {expected_questions * len(FAMILIES)} rows; found {len(rows)}"
        )
    if len(set(observed_pairs)) != len(observed_pairs):
        raise ValueError("Step 3 answers contain duplicate question-family rows")
    if set(observed_pairs) != expected_pairs or len({row["question_id"] for row in rows}) != expected_questions:
        raise ValueError("Step 3 answers do not cover every question in all four index families")
    model_ids = {row["model_id"] for row in rows}
    if len(model_ids) != 1:
        raise ValueError(f"Step 3 answers contain multiple model IDs: {sorted(model_ids)}")

    by_pair = {(row["question_id"], row["index_family"]): row for row in rows}
    qids = sorted({row["question_id"] for row in rows})
    seed_base = int(config["project"]["seed"])
    summary: list[dict[str, Any]] = []
    for family_index, family in enumerate(FAMILIES):
        family_rows = [by_pair[(qid, family)] for qid in qids]
        em = np.asarray([float(row["exact_match"]) for row in family_rows], dtype=float)
        f1 = np.asarray([float(row["token_f1"]) for row in family_rows], dtype=float)
        if family == "flat":
            em_delta = np.zeros_like(em)
            f1_delta = np.zeros_like(f1)
        else:
            em_delta = np.asarray([
                float(by_pair[(qid, family)]["exact_match"]) -
                float(by_pair[(qid, "flat")]["exact_match"])
                for qid in qids
            ], dtype=float)
            f1_delta = np.asarray([
                float(by_pair[(qid, family)]["token_f1"]) -
                float(by_pair[(qid, "flat")]["token_f1"])
                for qid in qids
            ], dtype=float)

        def mean_ci(values: np.ndarray, seed: int) -> tuple[float, float]:
            if family == "flat":
                return 0.0, 0.0
            rng = np.random.default_rng(seed)
            samples = rng.choice(values, size=(bootstrap_replicates, values.size), replace=True).mean(axis=1)
            low, high = np.quantile(samples, [0.025, 0.975])
            return float(low), float(high)

        em_low, em_high = mean_ci(em_delta, seed_base + family_index * 2)
        f1_low, f1_high = mean_ci(f1_delta, seed_base + family_index * 2 + 1)
        summary.append({
            "index_family": family,
            "questions": len(family_rows),
            "mean_exact_match": float(np.mean(em)),
            "mean_token_f1": float(np.mean(f1)),
            "mean_exact_match_delta_vs_flat": float(np.mean(em_delta)),
            "exact_match_delta_ci_low": em_low,
            "exact_match_delta_ci_high": em_high,
            "mean_token_f1_delta_vs_flat": float(np.mean(f1_delta)),
            "token_f1_delta_ci_low": f1_low,
            "token_f1_delta_ci_high": f1_high,
            "bootstrap_replicates": bootstrap_replicates if family != "flat" else 0,
            "seed": seed_base if family == "flat" else seed_base + family_index * 2,
            "model_id": next(iter(model_ids)),
        })

    output_path = results_dir / "step3_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    temporary.replace(output_path)
    return {
        "rows_analyzed": len(rows),
        "index_families": len(summary),
        "bootstrap_replicates": bootstrap_replicates,
        "summary_csv": str(output_path),
        "api_calls_made": 0,
    }


def _answer_row(request: dict[str, Any], answer: str, model_id: str, run_date: str) -> dict[str, Any]:
    question = request["question"]
    exact_match, token_f1 = answer_scores(answer, str(question["answer"]))
    return {
        "question_id": question["id"],
        "question": question["question"],
        "gold_answer": question["answer"],
        "index_family": request["index_family"],
        "index_setting_id": request["index_setting_id"],
        "retrieved_passages_json": json.dumps(request["passages"], ensure_ascii=False),
        "answer": answer,
        "exact_match": exact_match,
        "token_f1": token_f1,
        "prompt_hash": request["prompt_hash"],
        "model_id": model_id,
        "run_date": run_date,
    }


def run_step3(config: dict[str, Any], max_api_calls: int, root: Path = Path(".")) -> dict[str, Any]:
    import asyncio
    if max_api_calls < 0:
        raise ValueError("max_api_calls cannot be negative")
    from datetime import date
    import os
    from google import genai
    from google.genai import types

    root = root.resolve()
    load_dotenv(root / ".env", override=False)
    key_name = str(config["generation"]["api_key_env"])
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"Set {key_name} in the local .env file before generation")
    requests = _build_requests(config, root)
    cache_path = _cache_path(config, root)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version=str(config["generation"].get("api_version", "v1beta")),
            timeout=120_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    model_id = str(config["generation"]["model_id"])
    rpd_limit = int(config["generation"]["active_rate_limits"]["rpd"])
    if max_api_calls > rpd_limit:
        raise ValueError(f"max_api_calls ({max_api_calls}) exceeds the checked RPD cap ({rpd_limit})")
    rpm_limit = int(config["generation"]["active_rate_limits"]["rpm"])
    tpm_limit = int(config["generation"]["active_rate_limits"]["tpm"])
    target_rpm = min(rpm_limit, int(config["generation"]["target_rpm"]))
    batch_size = min(target_rpm, 5)
    batch_interval = 60.0 * batch_size / target_rpm
    initial_cooldown = float(config["generation"]["initial_rpm_cooldown_seconds"])
    run_date = date.today().isoformat()
    output_path = root / config["artifacts"]["results_dir"] / "rag_answers_raw.csv"
    examples = {request["prompt_hash"]: request for request in requests}
    uncached_requests: list[dict[str, Any]] = []
    with closing(_open_cache(cache_path)) as connection:
        for prompt_hash, request in examples.items():
            if _cached(connection, prompt_hash) is None:
                uncached_requests.append(request)

    # Group at most the active RPM into one 60-second window, and ensure the
    # local character-based estimate for each group's input plus output budget
    # remains below the reported TPM cap.
    planned = uncached_requests[:max_api_calls]
    batches: list[list[dict[str, Any]]] = []
    current_batch: list[dict[str, Any]] = []
    current_tokens = 0
    output_tokens = int(config["generation"]["max_output_tokens"])
    for request in planned:
        token_estimate = (len(SYSTEM_INSTRUCTION) + len(request["prompt"]) + 3) // 4 + output_tokens
        if current_batch and (len(current_batch) >= batch_size or current_tokens + token_estimate > tpm_limit):
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        current_batch.append(request)
        current_tokens += token_estimate
    if current_batch:
        batches.append(current_batch)

    async def generate_one(request: dict[str, Any], connection: sqlite3.Connection) -> tuple[str, str | None]:
        try:
            result = await client.aio.interactions.create(
                model=model_id,
                system_instruction=SYSTEM_INSTRUCTION,
                input=request["prompt"],
                generation_config={
                    "temperature": float(config["generation"]["temperature"]),
                    "max_output_tokens": output_tokens,
                },
            )
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code is None:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
            suffix = f":{status_code}" if status_code is not None else ""
            return "", f"{type(exc).__name__}{suffix}"
        answer = str(result.output_text or "").strip()
        if not answer:
            return "", "EmptyModelOutput"
        connection.execute(
            "INSERT OR REPLACE INTO responses "
            "(prompt_hash, model_id, answer, interaction_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (request["prompt_hash"], model_id, answer, getattr(result, "id", None), run_date),
        )
        connection.commit()
        return answer, None

    async def generate_batch(batch: list[dict[str, Any]], connection: sqlite3.Connection) -> list[tuple[str, str | None]]:
        results = await asyncio.gather(
            *(generate_one(request, connection) for request in batch),
            return_exceptions=True,
        )
        outcomes: list[tuple[str, str | None]] = []
        for result in results:
            if isinstance(result, BaseException):
                outcomes.append(("", type(result).__name__))
            else:
                outcomes.append(result)
        return outcomes

    async def send_batches(connection: sqlite3.Connection) -> tuple[int, int, list[str]]:
        attempted = 0
        succeeded = 0
        errors: list[str] = []
        try:
            if batches and initial_cooldown > 0:
                print(f"Waiting {initial_cooldown:g}s for the current RPM window to clear.", flush=True)
                await asyncio.sleep(initial_cooldown)
            for batch_index, batch in enumerate(batches):
                batch_started = time.monotonic()
                attempted += len(batch)
                print(f"Gemini requests attempted: {attempted}/{max_api_calls}", flush=True)
                outcomes = await generate_batch(batch, connection)
                batch_errors = [error for _, error in outcomes if error]
                succeeded += len(batch) - len(batch_errors)
                errors.extend(batch_errors)
                rate_limited = any(":429" in error or "ResourceExhausted" in error for error in batch_errors)
                server_failed = any(any(f":{code}" in error for code in (500, 502, 503, 504, 529))
                                    for error in batch_errors)
                if rate_limited or server_failed:
                    print(f"Stopping after API limit/server error(s); no retries will be made.", flush=True)
                    break
                if batch_errors:
                    print(f"Continuing after {len(batch_errors)} timeout/other failed request(s); no retries.", flush=True)
                if batch_index + 1 < len(batches):
                    wait_seconds = batch_interval - (time.monotonic() - batch_started)
                    if wait_seconds > 0:
                        await asyncio.sleep(wait_seconds)
        finally:
            await client.aio.aclose()
        return attempted, succeeded, errors

    with closing(_open_cache(cache_path)) as connection:
        attempted, succeeded, errors = asyncio.run(send_batches(connection))

    rows: list[dict[str, Any]] = []
    with closing(_open_cache(cache_path)) as connection:
        with connection:
            for request in requests:
                cached_response = _cached(connection, request["prompt_hash"])
                if cached_response is not None:
                    rows.append(_answer_row(request, cached_response[0], model_id, run_date))
    _write_csv(output_path, rows)
    with closing(_open_cache(cache_path)) as connection:
        with connection:
            remaining = sum(_cached(connection, prompt_hash) is None
                            for prompt_hash in {request["prompt_hash"] for request in requests})
    return {
        "model_id": model_id,
        "rows_written": len(rows),
        "api_calls_made": attempted,
        "successful_responses": succeeded,
        "remaining_prompts": remaining,
        "complete": remaining == 0,
        "error_types": errors,
        "answers_csv": str(output_path),
        "cache_db": str(cache_path),
        "run_date": run_date,
    }
