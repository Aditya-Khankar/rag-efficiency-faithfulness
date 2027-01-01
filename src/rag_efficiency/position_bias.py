from __future__ import annotations

import csv
import hashlib
import json
import random
import sqlite3
import time
from datetime import date
from contextlib import closing
from pathlib import Path
from typing import Any

from .generation import (
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    _cache_path,
    _open_cache,
    answer_scores,
    normalize_answer,
)


ORDER_CONDITIONS = ("original", "random_1", "random_2", "random_3", "random_4", "random_5",
                    "gold_first", "gold_last")
ORDER_PROMPT_VERSION = "rag-position-order-v2"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    fields = [
        "question_id", "condition", "condition_seed", "gold_in_top_k",
        "gold_passage_count", "ordered_passage_ids_json", "retrieved_passages_json",
        "prompt_hash", "prompt",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _condition_seed(base_seed: int, question_id: str, condition: str) -> int:
    raw = f"{base_seed}\0{question_id}\0{condition}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _make_order_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    context = "\n\n".join(
        f"[{rank}] {passage['title']}\n{passage['text']}"
        for rank, passage in enumerate(passages, start=1)
    )
    return (
        f"Question: {question}\n\n"
        f"Passages (in the supplied order):\n{context}\n\n"
        "Answer with only the shortest answer supported by these passages."
    )


def _prompt_hash(config: dict[str, Any], prompt: str, prompt_version: str = PROMPT_VERSION) -> str:
    payload = json.dumps({
        # The exact original Flat prompt must hash identically to Step 3 so its
        # cached response is reused. Passage order itself remains in `prompt`.
        "prompt_version": prompt_version,
        "model_id": config["generation"]["model_id"],
        "temperature": config["generation"]["temperature"],
        "max_output_tokens": config["generation"]["max_output_tokens"],
        "system_instruction": SYSTEM_INSTRUCTION,
        "prompt": prompt,
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _order_variants(
    question_id: str,
    passages: list[dict[str, Any]],
    supporting_titles: set[str],
    base_seed: int,
) -> list[tuple[str, int | None, list[dict[str, Any]], bool, int]]:
    normalize_title = lambda title: " ".join(str(title).casefold().split())
    gold = [p for p in passages if normalize_title(p["title"]) in supporting_titles]
    other = [p for p in passages if normalize_title(p["title"]) not in supporting_titles]
    gold_in_top_k = bool(gold)
    variants: list[tuple[str, int | None, list[dict[str, Any]], bool, int]] = [
        ("original", None, list(passages), gold_in_top_k, len(gold))
    ]
    for number in range(1, 6):
        condition = f"random_{number}"
        seed = _condition_seed(base_seed, question_id, condition)
        order = list(range(len(passages)))
        random.Random(seed).shuffle(order)
        variants.append((condition, seed, [passages[i] for i in order], gold_in_top_k, len(gold)))
    # Stable grouping keeps the existing order within gold and nongold passages.
    first = gold + other if gold_in_top_k else list(passages)
    last = other + gold if gold_in_top_k else list(passages)
    variants.extend([
        ("gold_first", None, first, gold_in_top_k, len(gold)),
        ("gold_last", None, last, gold_in_top_k, len(gold)),
    ])
    return variants


def plan_step4(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    source_path = results_dir / "rag_answers_raw.csv"
    if not source_path.exists():
        raise FileNotFoundError(f"Missing {source_path}; complete Step 3 first")
    all_rows = _read_csv(source_path)
    flat_rows = [row for row in all_rows if row.get("index_family") == "flat"]
    expected_questions = int(config["data"]["eval_questions"])
    by_question: dict[str, dict[str, str]] = {}
    for row in flat_rows:
        qid = row["question_id"]
        if qid in by_question:
            raise ValueError(f"Duplicate Flat row for question {qid}")
        by_question[qid] = row
    if len(by_question) != expected_questions:
        raise ValueError(
            f"Step 4 requires {expected_questions} Flat retrieval rows; found {len(by_question)}"
        )

    processed_dir = root / config["artifacts"]["processed_dir"]
    eval_path = processed_dir / "eval_questions.jsonl"
    questions = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(questions) != expected_questions:
        raise ValueError(f"Expected {expected_questions} evaluation questions; found {len(questions)}")
    question_by_id = {str(item["id"]): item for item in questions}
    if set(question_by_id) != set(by_question):
        raise ValueError("Flat result IDs do not match the evaluation question IDs")

    base_seed = int(config["project"]["seed"])
    model_id = str(config["generation"]["model_id"])
    manifest_rows: list[dict[str, Any]] = []
    unique_prompts: dict[str, str] = {}
    for question_id in sorted(by_question):
        source = by_question[question_id]
        passages = json.loads(source["retrieved_passages_json"])
        question = question_by_id[question_id]
        titles = {" ".join(str(item[0]).casefold().split()) for item in question.get("supporting_facts", [])}
        variants = _order_variants(question_id, passages, titles, base_seed)
        for condition, condition_seed, ordered, gold_in_top_k, gold_count in variants:
            prompt = _make_order_prompt(str(question["question"]), ordered)
            prompt_hash = _prompt_hash(config, prompt, ORDER_PROMPT_VERSION)
            unique_prompts.setdefault(prompt_hash, prompt)
            manifest_rows.append({
                "question_id": question_id,
                "condition": condition,
                "condition_seed": "" if condition_seed is None else condition_seed,
                "gold_in_top_k": str(gold_in_top_k).lower(),
                "gold_passage_count": gold_count,
                "ordered_passage_ids_json": json.dumps([p["id"] for p in ordered], ensure_ascii=False),
                "retrieved_passages_json": json.dumps(ordered, ensure_ascii=False),
                "prompt_hash": prompt_hash,
                "prompt": prompt,
            })

    cache_path = _cache_path(config, root)
    with closing(_open_cache(cache_path)) as connection:
        cached = sum(connection.execute(
            "SELECT 1 FROM responses WHERE prompt_hash = ?", (digest,)
        ).fetchone() is not None for digest in unique_prompts)
    manifest_path = results_dir / "step4_order_manifest.csv"
    _atomic_write_csv(manifest_path, manifest_rows)
    uncached = len(unique_prompts) - cached
    return {
        "model_id": model_id,
        "questions": expected_questions,
        "conditions_per_question": len(ORDER_CONDITIONS),
        "condition_rows": len(manifest_rows),
        "unique_prompt_hashes": len(unique_prompts),
        "cached_prompt_hashes": cached,
        "uncached_api_calls": uncached,
        "gold_retrieved_questions": sum(
            row["condition"] == "original" and row["gold_in_top_k"] == "true" for row in manifest_rows
        ),
        "api_calls_made": 0,
        "manifest_csv": str(manifest_path),
    }


def _cached_response(connection: sqlite3.Connection, prompt_hash: str) -> tuple[str, str, str] | None:
    row = connection.execute(
        "SELECT answer, model_id, created_at FROM responses WHERE prompt_hash = ?", (prompt_hash,)
    ).fetchone()
    return None if row is None else (str(row[0]), str(row[1]), str(row[2]))


def _write_position_answers(
    config: dict[str, Any], root: Path, manifest_rows: list[dict[str, str]],
) -> tuple[Path, int]:
    processed_dir = root / config["artifacts"]["processed_dir"]
    questions = [json.loads(line) for line in
                 (processed_dir / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    question_by_id = {str(item["id"]): item for item in questions}
    output_rows: list[dict[str, Any]] = []
    expected_model = str(config["generation"]["model_id"])
    with closing(_open_cache(_cache_path(config, root))) as connection:
        for item in manifest_rows:
            cached = _cached_response(connection, item["prompt_hash"])
            if cached is None:
                continue
            answer, model_id, run_date = cached
            if model_id != expected_model:
                raise ValueError(f"Cached model mismatch for prompt {item['prompt_hash']}")
            question = question_by_id[item["question_id"]]
            exact_match, token_f1 = answer_scores(answer, str(question["answer"]))
            output_rows.append({
                "question_id": item["question_id"],
                "condition": item["condition"],
                "condition_seed": item["condition_seed"],
                "gold_in_top_k": item["gold_in_top_k"],
                "gold_passage_count": item["gold_passage_count"],
                "ordered_passage_ids_json": item["ordered_passage_ids_json"],
                "retrieved_passages_json": item["retrieved_passages_json"],
                "answer": answer,
                "exact_match": exact_match,
                "token_f1": token_f1,
                "prompt_hash": item["prompt_hash"],
                "model_id": model_id,
                "run_date": run_date,
            })
    output_path = root / config["artifacts"]["results_dir"] / "step4_position_answers.csv"
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "question_id", "condition", "condition_seed", "gold_in_top_k", "gold_passage_count",
        "ordered_passage_ids_json", "retrieved_passages_json", "answer", "exact_match", "token_f1",
        "prompt_hash", "model_id", "run_date",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(output_path)
    return output_path, len(output_rows)


def run_step4(config: dict[str, Any], max_api_calls: int, root: Path = Path(".")) -> dict[str, Any]:
    import asyncio
    import os

    if max_api_calls < 0:
        raise ValueError("max_api_calls cannot be negative")
    root = root.resolve()
    plan = plan_step4(config, root)
    results_dir = root / config["artifacts"]["results_dir"]
    step3_rows = _read_csv(results_dir / "rag_answers_raw.csv")
    step3_complete = (
        len(step3_rows) == int(config["data"]["eval_questions"]) * 4
        and len({(row["question_id"], row["index_family"]) for row in step3_rows}) == len(step3_rows)
    )
    if max_api_calls > 0 and not step3_complete:
        raise RuntimeError("Step 4 generation is gated until all 1,200 Step 3 rows are complete")

    manifest_rows = _read_csv(Path(plan["manifest_csv"]))
    unique_requests: dict[str, str] = {}
    for row in manifest_rows:
        unique_requests.setdefault(row["prompt_hash"], row["prompt"])
    cache_path = _cache_path(config, root)
    uncached: list[tuple[str, str]] = []
    with closing(_open_cache(cache_path)) as connection:
        for digest, prompt in unique_requests.items():
            if _cached_response(connection, digest) is None:
                uncached.append((digest, prompt))
    planned = uncached[:max_api_calls]
    attempted = 0
    succeeded = 0
    errors: list[str] = []
    model_id = str(config["generation"]["model_id"])

    if max_api_calls > int(config["generation"]["active_rate_limits"]["rpd"]):
        raise ValueError("max_api_calls exceeds the configured RPD limit")

    if planned:
        from google import genai
        from google.genai import types
        from dotenv import load_dotenv

        load_dotenv(root / ".env", override=False)
        key_name = str(config["generation"]["api_key_env"])
        api_key = os.environ.get(key_name)
        if not api_key:
            raise RuntimeError(f"Set {key_name} in the local .env file before generation")
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version=str(config["generation"].get("api_version", "v1beta")),
                timeout=120_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        rpm = min(int(config["generation"]["active_rate_limits"]["rpm"]),
                  int(config["generation"]["target_rpm"]))
        # Keep a strict inter-request interval instead of sending bursts. A
        # five-request burst at each nominal window boundary can register as
        # 16 requests in a rolling 60-second quota window.
        batch_size = 1
        batch_interval = 60.0 / rpm
        max_tokens = int(config["generation"]["max_output_tokens"])
        tpm_limit = int(config["generation"]["active_rate_limits"]["tpm"])
        batches: list[list[tuple[str, str]]] = []
        current: list[tuple[str, str]] = []
        token_total = 0
        for request in planned:
            estimated = (len(SYSTEM_INSTRUCTION) + len(request[1]) + 3) // 4 + max_tokens
            if current and (len(current) >= batch_size or token_total + estimated > tpm_limit):
                batches.append(current)
                current, token_total = [], 0
            current.append(request)
            token_total += estimated
        if current:
            batches.append(current)

        async def generate_one(digest: str, prompt: str, connection: sqlite3.Connection) -> str | None:
            try:
                result = await client.aio.interactions.create(
                    model=model_id,
                    system_instruction=SYSTEM_INSTRUCTION,
                    input=prompt,
                    generation_config={"temperature": float(config["generation"]["temperature"]),
                                       "max_output_tokens": max_tokens},
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status is None:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                return f"{type(exc).__name__}:{status}" if status is not None else type(exc).__name__
            answer = str(result.output_text or "").strip()
            if not answer:
                return "EmptyModelOutput"
            connection.execute(
                "INSERT OR REPLACE INTO responses "
                "(prompt_hash, model_id, answer, interaction_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (digest, model_id, answer, getattr(result, "id", None), date.today().isoformat()),
            )
            connection.commit()
            return None

        async def run_batches(connection: sqlite3.Connection) -> tuple[int, int, list[str]]:
            attempted_count = success_count = 0
            error_types: list[str] = []
            consecutive_server_errors = 0
            try:
                cooldown = float(config["generation"]["initial_rpm_cooldown_seconds"])
                if batches and cooldown > 0:
                    print(f"Waiting {cooldown:g}s for the current RPM window to clear.", flush=True)
                    await asyncio.sleep(cooldown)
                for batch_index, batch in enumerate(batches):
                    started = time.monotonic()
                    attempted_count += len(batch)
                    print(f"Gemini position requests attempted: {attempted_count}/{max_api_calls}", flush=True)
                    outcomes = await asyncio.gather(
                        *(generate_one(digest, prompt, connection) for digest, prompt in batch),
                        return_exceptions=True,
                    )
                    batch_errors = [type(result).__name__ if isinstance(result, BaseException) else result
                                    for result in outcomes if isinstance(result, BaseException) or result]
                    success_count += len(batch) - len(batch_errors)
                    error_types.extend(str(error) for error in batch_errors)
                    if any(":429" in str(error) or "ResourceExhausted" in str(error)
                           for error in batch_errors):
                        print("Stopping after API rate limit; no retries will be made.", flush=True)
                        break
                    if batch_errors:
                        print(f"Continuing after {len(batch_errors)} failed request(s); no retries.", flush=True)
                        server_error = any(
                            any(f":{code}" in str(error) for code in (500, 502, 503, 504, 529))
                            or "APITimeoutError" in str(error)
                            for error in batch_errors
                        )
                        consecutive_server_errors = consecutive_server_errors + 1 if server_error else 0
                        if consecutive_server_errors >= 3:
                            print("Stopping after three consecutive server/timeout failures.", flush=True)
                            break
                    else:
                        consecutive_server_errors = 0
                    if batch_index + 1 < len(batches):
                        pause = batch_interval - (time.monotonic() - started)
                        if pause > 0:
                            await asyncio.sleep(pause)
            finally:
                await client.aio.aclose()
            return attempted_count, success_count, error_types

        with closing(_open_cache(cache_path)) as connection:
            attempted, succeeded, errors = asyncio.run(run_batches(connection))

    output_path, rows_written = _write_position_answers(config, root, manifest_rows)
    with closing(_open_cache(cache_path)) as connection:
        remaining = sum(_cached_response(connection, digest) is None for digest in unique_requests)
    return {
        "model_id": model_id,
        "condition_rows": len(manifest_rows),
        "rows_written": rows_written,
        "api_calls_made": attempted,
        "successful_responses": succeeded,
        "remaining_prompts": remaining,
        "complete": remaining == 0,
        "error_types": errors,
        "answers_csv": str(output_path),
        "manifest_csv": str(plan["manifest_csv"]),
    }


def _bootstrap_mean_ci(values: list[float], seed: int, replicates: int = 10_000) -> tuple[float, float]:
    import numpy as np

    if not values:
        return float("nan"), float("nan")
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(replicates, len(data)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def analyze_step4(config: dict[str, Any], root: Path = Path("."),
                  bootstrap_replicates: int = 10_000) -> dict[str, Any]:
    import numpy as np

    root = root.resolve()
    results_dir = root / config["artifacts"]["results_dir"]
    answer_path = results_dir / "step4_position_answers.csv"
    if not answer_path.exists():
        raise FileNotFoundError(f"Missing {answer_path}; run the Step 4 runner first")
    rows = _read_csv(answer_path)
    expected_questions = int(config["data"]["eval_questions"])
    expected_pairs = {(qid, condition) for qid in
                      (row["question_id"] for row in _read_csv(results_dir / "rag_answers_raw.csv")
                       if row.get("index_family") == "flat")
                      for condition in ORDER_CONDITIONS}
    observed_pairs = [(row["question_id"], row["condition"]) for row in rows]
    expected_rows = expected_questions * len(ORDER_CONDITIONS)
    if len(rows) != expected_rows:
        raise ValueError(f"Step 4 analysis requires {expected_rows} rows; found {len(rows)}")
    if len(set(observed_pairs)) != len(observed_pairs):
        raise ValueError("Step 4 answers contain duplicate question-condition rows")
    if set(observed_pairs) != expected_pairs or len(expected_pairs) != expected_questions * len(ORDER_CONDITIONS):
        raise ValueError("Step 4 answers do not cover the expected Flat questions and all order conditions")
    model_ids = {row["model_id"] for row in rows}
    if len(model_ids) != 1:
        raise ValueError(f"Step 4 answers contain multiple model IDs: {sorted(model_ids)}")

    by_pair = {(row["question_id"], row["condition"]): row for row in rows}
    original = {qid: by_pair[(qid, "original")] for qid in {row["question_id"] for row in rows}}
    condition_summaries: list[dict[str, Any]] = []
    base_seed = int(config["project"]["seed"])
    for condition in ORDER_CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition]
        if condition in {"gold_first", "gold_last"}:
            condition_rows = [row for row in condition_rows if row["gold_in_top_k"].lower() == "true"]
        flip_values = [float(normalize_answer(row["answer"]) != normalize_answer(original[row["question_id"]]["answer"]))
                       for row in condition_rows]
        f1_deltas = [float(row["token_f1"]) - float(original[row["question_id"]]["token_f1"])
                     for row in condition_rows]
        f1_values = [float(row["token_f1"]) for row in condition_rows]
        em_values = [float(row["exact_match"]) for row in condition_rows]
        seed = _condition_seed(base_seed, "step4-summary", condition)
        flip_low, flip_high = _bootstrap_mean_ci(flip_values, seed, bootstrap_replicates)
        delta_low, delta_high = _bootstrap_mean_ci(f1_deltas, seed + 1, bootstrap_replicates)
        condition_summaries.append({
            "condition": condition,
            "questions": len(condition_rows),
            "gold_in_top_k_questions": sum(row["gold_in_top_k"].lower() == "true" for row in condition_rows),
            "exact_match": float(np.mean(em_values)) if em_values else float("nan"),
            "token_f1": float(np.mean(f1_values)) if f1_values else float("nan"),
            "answer_flip_rate_vs_original": float(np.mean(flip_values)) if flip_values else float("nan"),
            "flip_rate_ci_low": flip_low,
            "flip_rate_ci_high": flip_high,
            "token_f1_delta_vs_original": float(np.mean(f1_deltas)) if f1_deltas else float("nan"),
            "token_f1_delta_ci_low": delta_low,
            "token_f1_delta_ci_high": delta_high,
            "bootstrap_replicates": bootstrap_replicates,
            "seed": seed,
            "model_id": next(iter(model_ids)),
        })

    # For random orders, assign each case the rank of the first retrieved supporting
    # passage. Average repeated observations within question/rank before bootstrapping
    # so each question has equal weight at a given rank.
    rank_to_question_deltas: dict[int, dict[str, list[float]]] = {}
    rank_to_question_f1: dict[int, dict[str, list[float]]] = {}
    support_by_question: dict[str, set[str]] = {}
    question_path = root / config["artifacts"]["processed_dir"] / "eval_questions.jsonl"
    for line in question_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            question = json.loads(line)
            support_by_question[str(question["id"])] = {
                " ".join(str(item[0]).casefold().split()) for item in question.get("supporting_facts", [])
            }
    for row in rows:
        if not row["condition"].startswith("random_") or row["gold_in_top_k"].lower() != "true":
            continue
        passages = json.loads(row["retrieved_passages_json"])
        supporting = support_by_question[row["question_id"]]
        ranks = [index for index, passage in enumerate(passages, start=1)
                 if " ".join(str(passage["title"]).casefold().split()) in supporting]
        if not ranks:
            continue
        rank = min(ranks)
        qid = row["question_id"]
        delta = float(row["token_f1"]) - float(original[qid]["token_f1"])
        rank_to_question_deltas.setdefault(rank, {}).setdefault(qid, []).append(delta)
        rank_to_question_f1.setdefault(rank, {}).setdefault(qid, []).append(float(row["token_f1"]))

    rank_summaries: list[dict[str, Any]] = []
    for rank in sorted(rank_to_question_deltas):
        per_question_delta = [float(np.mean(values)) for values in rank_to_question_deltas[rank].values()]
        per_question_f1 = [float(np.mean(values)) for values in rank_to_question_f1[rank].values()]
        seed = _condition_seed(base_seed, "gold-rank", str(rank))
        low, high = _bootstrap_mean_ci(per_question_delta, seed, bootstrap_replicates)
        rank_summaries.append({
            "first_gold_rank": rank,
            "questions": len(per_question_f1),
            "random_order_observations": sum(len(values) for values in rank_to_question_f1[rank].values()),
            "mean_token_f1": float(np.mean(per_question_f1)),
            "mean_token_f1_delta_vs_original": float(np.mean(per_question_delta)),
            "token_f1_delta_ci_low": low,
            "token_f1_delta_ci_high": high,
            "bootstrap_replicates": bootstrap_replicates,
            "seed": seed,
            "model_id": next(iter(model_ids)),
        })

    def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
        temporary = path.with_suffix(path.suffix + ".partial")
        fields = list(data[0]) if data else []
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
        temporary.replace(path)

    summary_path = results_dir / "step4_order_summary.csv"
    rank_path = results_dir / "step4_f1_by_gold_position.csv"
    write_csv(summary_path, condition_summaries)
    write_csv(rank_path, rank_summaries)
    return {
        "questions": expected_questions,
        "conditions": len(ORDER_CONDITIONS),
        "answer_rows": len(rows),
        "model_id": next(iter(model_ids)),
        "summary_csv": str(summary_path),
        "gold_position_csv": str(rank_path),
        "bootstrap_replicates": bootstrap_replicates,
    }
