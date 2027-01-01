from __future__ import annotations

import hashlib
import csv
import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi


def _normalize_hotpot_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize the official Hub parquet schema to the original JSON schema."""
    context = row.get("context", [])
    if isinstance(context, dict):
        context = list(zip(context.get("title", []), context.get("sentences", [])))
    supporting = row.get("supporting_facts", [])
    if isinstance(supporting, dict):
        supporting = list(zip(supporting.get("title", []), supporting.get("sent_id", [])))
    return {**row, "_id": row.get("id") or row.get("_id"), "context": context,
            "supporting_facts": supporting}


def _reservoir_sample(records: Iterable[dict[str, Any]], size: int, rng: random.Random) -> tuple[list[dict[str, Any]], int]:
    reservoir: list[dict[str, Any]] = []
    seen = 0
    for seen, record in enumerate(records, start=1):
        if len(reservoir) < size:
            reservoir.append(_normalize_hotpot_row(record))
            continue
        position = rng.randrange(seen)
        if position < size:
            reservoir[position] = _normalize_hotpot_row(record)
    return reservoir, seen


def _stable_question_id(item: dict[str, Any]) -> str:
    raw = item.get("_id") or item.get("id")
    if raw:
        return str(raw)
    payload = json.dumps([item.get("question", ""), item.get("answer", "")], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _passage_id(title: str, text: str) -> str:
    canonical = f"{title.strip()}\n{text.strip()}".encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _as_passages(question_record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for title, sentences in question_record.get("context", []):
        body = " ".join(str(sentence).strip() for sentence in sentences if str(sentence).strip())
        if body:
            yield {"title": str(title), "text": body}


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    temporary.replace(path)
    return count


def _write_step1_summary(root: Path, config: dict[str, Any], embedding_manifest: dict[str, Any]) -> None:
    processed_dir = root / config["artifacts"]["processed_dir"]
    dataset_manifest = json.loads((processed_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    results_dir = root / config["artifacts"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    destination = results_dir / "step1_data_summary.csv"
    temporary = destination.with_suffix(".csv.partial")
    rows = [
        ("official_train_questions_seen", dataset_manifest["official_train_questions_seen"], "questions"),
        ("corpus_source_questions", dataset_manifest["corpus_source_questions"], "questions"),
        ("eval_questions", dataset_manifest["eval_questions"], "questions"),
        ("tuning_questions", dataset_manifest["tuning_questions"], "questions"),
        ("unique_passages", dataset_manifest["unique_passages"], "passages"),
        ("embedding_rows", embedding_manifest["rows"], "vectors"),
        ("embedding_dimensions", embedding_manifest["dimensions"], "dimensions"),
        ("embedding_model", embedding_manifest["model"], "model_id"),
        ("embedding_device", embedding_manifest["device"], "device"),
        ("embeddings_normalized", embedding_manifest["normalized"], "boolean"),
        ("eval_tuning_ids_disjoint", dataset_manifest["eval_tuning_ids_disjoint"], "boolean"),
        ("all_eval_support_titles_in_corpus", dataset_manifest["all_eval_support_titles_in_corpus"], "boolean"),
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit"])
        writer.writerows(rows)
    temporary.replace(destination)


def prepare_dataset(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    data_cfg = config["data"]
    processed_dir = root / config["artifacts"]["processed_dir"]
    dataset_id = data_cfg["hub_dataset_id"]
    dataset_config = data_cfg["hub_config"]
    manifest_path = processed_dir / "dataset_manifest.json"
    configured_revision = data_cfg.get("hub_revision", "main")
    revision = configured_revision
    if configured_revision == "main" and manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior.get("dataset_id") == dataset_id and prior.get("dataset_config") == dataset_config:
            revision = prior.get("dataset_revision", "main")
    if revision == "main":
        revision = HfApi().dataset_info(dataset_id, revision="main").sha
    train_stream = load_dataset(dataset_id, dataset_config, split="train", streaming=True, revision=revision)
    dev_stream = load_dataset(dataset_id, dataset_config, split="validation", streaming=True, revision=revision)

    n_eval = int(data_cfg["eval_questions"])
    n_tune = int(data_cfg["tuning_questions"])
    n_background = int(data_cfg["corpus_background_train_questions"])
    n_corpus_questions = int(data_cfg["corpus_source_questions"])
    if n_eval + n_tune + n_background != n_corpus_questions:
        raise ValueError("eval + tuning + background source questions must equal corpus_source_questions")
    rng = random.Random(int(config["project"]["seed"]))
    official_dev = [_normalize_hotpot_row(row) for row in dev_stream]
    if len(official_dev) < n_eval + n_tune:
        raise ValueError("Official HotpotQA validation split is smaller than the configured sample")
    sampled_dev = rng.sample(official_dev, n_eval + n_tune)
    eval_rows = sampled_dev[:n_eval]
    tuning_rows = sampled_dev[n_eval:]
    background_rows, train_seen = _reservoir_sample(
        train_stream, n_background, random.Random(int(config["project"]["seed"]) + 1)
    )
    if len(background_rows) != n_background:
        raise ValueError("Official HotpotQA train split is smaller than the configured sample")
    corpus_source_rows = [*eval_rows, *tuning_rows, *background_rows]

    def question_output(row: dict[str, Any], split: str) -> dict[str, Any]:
        return {
            "id": _stable_question_id(row),
            "question": row["question"],
            "answer": row.get("answer"),
            "supporting_facts": row.get("supporting_facts", []),
            "type": row.get("type"),
            "level": row.get("level"),
            "split": split,
        }

    eval_out = [question_output(row, "eval") for row in eval_rows]
    tuning_out = [question_output(row, "tuning") for row in tuning_rows]
    eval_count = _write_jsonl(processed_dir / "eval_questions.jsonl", eval_out)
    tuning_count = _write_jsonl(processed_dir / "tuning_questions.jsonl", tuning_out)

    passages: dict[str, dict[str, Any]] = {}
    title_to_ids: dict[str, set[str]] = {}
    for source_row in corpus_source_rows:
        source_id = _stable_question_id(source_row)
        for passage in _as_passages(source_row):
            pid = _passage_id(passage["title"], passage["text"])
            if pid not in passages:
                passages[pid] = {"id": pid, "title": passage["title"], "text": passage["text"], "source_question_ids": []}
            passages[pid]["source_question_ids"].append(source_id)
            title_to_ids.setdefault(passage["title"], set()).add(pid)

    corpus_records = list(passages.values())
    for item in corpus_records:
        item["source_question_ids"] = sorted(set(item["source_question_ids"]))
    corpus_count = _write_jsonl(processed_dir / "corpus.jsonl", corpus_records)

    available_titles = set(title_to_ids)
    missing_support: list[tuple[str, str]] = []
    for row in eval_out:
        for title, _sentence_index in row["supporting_facts"]:
            if title not in available_titles:
                missing_support.append((row["id"], title))
    if missing_support:
        raise ValueError(f"{len(missing_support)} evaluation supporting titles absent from corpus; first={missing_support[0]}")

    manifest = {
        "dataset": "HotpotQA distractor",
        "dataset_id": dataset_id,
        "dataset_config": dataset_config,
        "dataset_revision": revision,
        "seed": int(config["project"]["seed"]),
        "official_dev_source_questions": n_eval + n_tune,
        "official_train_questions_seen": train_seen,
        "official_train_background_questions": n_background,
        "corpus_source_questions": len(corpus_source_rows),
        "unique_passages": corpus_count,
        "eval_questions": eval_count,
        "tuning_questions": tuning_count,
        "eval_tuning_ids_disjoint": not bool({x["id"] for x in eval_out} & {x["id"] for x in tuning_out}),
        "all_eval_support_titles_in_corpus": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def embed_corpus(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    import torch
    from sentence_transformers import SentenceTransformer

    processed_dir = root / config["artifacts"]["processed_dir"]
    corpus_path = processed_dir / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Missing {corpus_path}; run prepare-data first")
    corpus: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                corpus.append(json.loads(line))

    model_name = config["embeddings"]["model"]
    normalize = bool(config["embeddings"]["normalize"])
    batch_size = int(config["embeddings"]["batch_size"])
    texts = [f"{p['title']}\n{p['text']}" for p in corpus]
    passage_ids = [p["id"] for p in corpus]
    corpus_digest = hashlib.sha256("\n".join(passage_ids).encode("utf-8")).hexdigest()
    embeddings_path = processed_dir / "passage_embeddings.npy"
    partial_path = processed_dir / "passage_embeddings.npy.partial"
    ids_path = processed_dir / "passage_ids.json"
    progress_path = processed_dir / "embedding_progress.json"
    manifest_path = processed_dir / "embedding_manifest.json"

    if embeddings_path.exists() and manifest_path.exists() and ids_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if manifest.get("corpus_digest") == corpus_digest and saved_ids == passage_ids and manifest.get("model") == model_name and manifest.get("normalized") == normalize:
            saved = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
            if saved.shape == (len(corpus), int(manifest["dimensions"])):
                _write_step1_summary(root, config, manifest)
                return manifest

    torch.set_num_threads(int(config["embeddings"]["torch_num_threads"]))
    model = SentenceTransformer(model_name, device="cpu")
    dimension = int(model.get_embedding_dimension())
    expected = {"corpus_digest": corpus_digest, "model": model_name, "normalized": normalize,
                "rows": len(texts), "dimensions": dimension}
    completed_rows = 0
    if partial_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if all(progress.get(key) == value for key, value in expected.items()):
            try:
                partial = np.lib.format.open_memmap(partial_path, mode="r+")
                if partial.shape == (len(texts), dimension) and partial.dtype == np.float32:
                    completed_rows = min(int(progress.get("completed_rows", 0)), len(texts))
                else:
                    del partial
                    partial_path.unlink(missing_ok=True)
            except (OSError, ValueError):
                partial_path.unlink(missing_ok=True)
        else:
            partial_path.unlink(missing_ok=True)
    if completed_rows == 0:
        partial = np.lib.format.open_memmap(partial_path, mode="w+", dtype=np.float32, shape=(len(texts), dimension))
    else:
        partial = np.lib.format.open_memmap(partial_path, mode="r+")

    batch_number = 0
    for start in range(completed_rows, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        batch = model.encode(
            texts[start:stop], batch_size=batch_size, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=normalize,
        ).astype(np.float32, copy=False)
        partial[start:stop] = batch
        partial.flush()
        batch_number += 1
        state = {**expected, "completed_rows": stop}
        temporary_progress = progress_path.with_suffix(".json.partial")
        temporary_progress.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary_progress.replace(progress_path)
        if batch_number % 10 == 0 or stop == len(texts):
            print(f"Embedded {stop}/{len(texts)} passages", flush=True)
    partial.flush()
    del partial
    partial_path.replace(embeddings_path)
    embeddings_path = processed_dir / "passage_embeddings.npy"
    ids_path.write_text(json.dumps(passage_ids, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {
        "model": model_name,
        "device": "cpu",
        "normalized": normalize,
        "rows": len(texts),
        "dimensions": dimension,
        "dtype": "float32",
        "corpus_digest": corpus_digest,
        "file": str(embeddings_path.as_posix()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_step1_summary(root, config, manifest)
    return manifest
