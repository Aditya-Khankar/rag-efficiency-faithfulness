from __future__ import annotations

import csv
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _query_vectors(config: dict[str, Any], root: Path, questions: list[dict[str, Any]]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    processed = root / config["artifacts"]["processed_dir"]
    ids = [row["id"] for row in questions]
    digest = hashlib.sha256("\n".join(f"{row['id']}\t{row['question']}" for row in questions).encode("utf-8")).hexdigest()
    vector_path = processed / "tuning_query_embeddings.npy"
    manifest_path = processed / "tuning_query_embedding_manifest.json"
    if vector_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        if manifest.get("digest") == digest and vectors.shape == (len(questions), 384):
            return np.asarray(vectors, dtype=np.float32)

    model_cfg = config["embeddings"]
    model = SentenceTransformer(model_cfg["model"], device="cpu")
    vectors = model.encode(
        [row["question"] for row in questions],
        batch_size=int(model_cfg["batch_size"]),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=bool(model_cfg["normalize"]),
    ).astype(np.float32, copy=False)
    temporary = vector_path.with_suffix(".npy.partial")
    with temporary.open("wb") as handle:
        np.save(handle, vectors, allow_pickle=False)
    temporary.replace(vector_path)
    _atomic_json(manifest_path, {"digest": digest, "model": model_cfg["model"], "rows": len(questions),
                                 "dimensions": int(vectors.shape[1]), "device": "cpu"})
    return vectors


def _candidate_settings(config: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    index_cfg = config["index"]
    result = [("flat", "flat", {"type": "flat"})]
    for family in ("ivf", "hnsw", "pq"):
        for candidate in index_cfg[f"{family}_candidates"]:
            signature = "_".join(f"{key}{value}" for key, value in candidate.items())
            result.append((family, f"{family}_{signature}", dict(candidate)))
    return result


def _build_index(family: str, setting: dict[str, Any], vectors: np.ndarray) -> tuple[faiss.Index, float]:
    dimension = int(vectors.shape[1])
    started = time.perf_counter()
    if family == "flat":
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
    elif family == "ivf":
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantizer, dimension, int(setting["nlist"]), faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.add(vectors)
        index.nprobe = int(setting["nprobe"])
    elif family == "hnsw":
        index = faiss.IndexHNSWFlat(dimension, int(setting["m"]), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = int(setting["ef_construction"])
        index.hnsw.efSearch = int(setting["ef_search"])
        index.add(vectors)
    elif family == "pq":
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFPQ(
            quantizer, dimension, int(setting["nlist"]), int(setting["m"]), int(setting["nbits"]),
            faiss.METRIC_INNER_PRODUCT,
        )
        index.train(vectors)
        index.add(vectors)
        index.nprobe = int(setting["nprobe"])
    else:
        raise ValueError(f"Unsupported index family: {family}")
    return index, time.perf_counter() - started


def _query_recall(reference: np.ndarray, candidate: np.ndarray, k: int) -> float:
    expected = set(int(item) for item in reference[:k] if item >= 0)
    actual = set(int(item) for item in candidate[:k] if item >= 0)
    return len(expected & actual) / k


def benchmark_indexes(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    processed = root / config["artifacts"]["processed_dir"]
    results_dir = root / config["artifacts"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    corpus_manifest = json.loads((processed / "embedding_manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(processed / "passage_embeddings.npy", mmap_mode="r", allow_pickle=False)
    questions = _read_jsonl(processed / "tuning_questions.jsonl")
    query_vectors = _query_vectors(config, root, questions)
    if vectors.shape[0] != int(corpus_manifest["rows"]):
        raise ValueError("Corpus vector count does not match the embedding manifest")
    if query_vectors.shape != (len(questions), vectors.shape[1]):
        raise ValueError("Query/corpus embedding dimensions do not match")

    faiss.omp_set_num_threads(int(config["index"]["num_threads"]))
    max_k = int(config["index"]["top_k"])
    settings = _candidate_settings(config)
    flat_index, flat_build_seconds = _build_index("flat", {"type": "flat"}, vectors)
    _, ground_truth = flat_index.search(query_vectors, max_k)
    repeats = int(config["index"]["latency_repeats"])
    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for family, setting_id, setting in settings:
        if family == "flat":
            index, build_seconds = flat_index, flat_build_seconds
        else:
            index, build_seconds = _build_index(family, setting, vectors)
        serialized_bytes = int(faiss.serialize_index(index).nbytes)
        candidate_ids = np.empty((len(questions), max_k), dtype=np.int64)
        query_recalls = {1: [], 5: [], 10: []}
        for query_idx, query_vector in enumerate(query_vectors):
            _, result_ids = index.search(query_vector.reshape(1, -1), max_k)
            candidate_ids[query_idx] = result_ids[0]
            for k in query_recalls:
                query_recalls[k].append(_query_recall(ground_truth[query_idx], result_ids[0], k))

        latencies: list[float] = []
        for repeat in range(1, repeats + 1):
            for query_idx, query_vector in enumerate(query_vectors):
                started = time.perf_counter()
                index.search(query_vector.reshape(1, -1), max_k)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                latencies.append(elapsed_ms)
                raw_rows.append({
                    "family": family,
                    "setting_id": setting_id,
                    "settings_json": json.dumps(setting, sort_keys=True),
                    "question_id": questions[query_idx]["id"],
                    "repeat": repeat,
                    "latency_ms": elapsed_ms,
                    "recall_at_1": query_recalls[1][query_idx],
                    "recall_at_5": query_recalls[5][query_idx],
                    "recall_at_10": query_recalls[10][query_idx],
                    "build_seconds": build_seconds,
                    "serialized_index_bytes": serialized_bytes,
                })

        summary_rows.append({
            "family": family,
            "setting_id": setting_id,
            "settings_json": json.dumps(setting, sort_keys=True),
            "recall_at_1": statistics.fmean(query_recalls[1]),
            "recall_at_5": statistics.fmean(query_recalls[5]),
            "recall_at_10": statistics.fmean(query_recalls[10]),
            "p50_latency_ms": float(np.quantile(np.asarray(latencies), 0.50)),
            "p95_latency_ms": float(np.quantile(np.asarray(latencies), 0.95)),
            "build_seconds": build_seconds,
            "serialized_index_bytes": serialized_bytes,
            "n_queries": len(questions),
            "n_repeats": repeats,
            "selected_for_rag": False,
        })
        if family != "flat":
            del index

    for family in ("ivf", "hnsw", "pq"):
        family_rows = [row for row in summary_rows if row["family"] == family]
        selected = min(family_rows, key=lambda row: (-row["recall_at_10"], row["p95_latency_ms"], row["serialized_index_bytes"]))
        selected["selected_for_rag"] = True
    for row in summary_rows:
        if row["family"] == "flat":
            row["selected_for_rag"] = True

    raw_path = results_dir / "index_benchmark_raw.csv"
    summary_path = results_dir / "index_benchmark_summary.csv"
    _write_csv(raw_path, raw_rows)
    _write_csv(summary_path, summary_rows)
    _plot_benchmark(summary_path, results_dir / "index_benchmark_latency_recall.png")
    return {"raw_csv": str(raw_path), "summary_csv": str(summary_path), "plot": str(results_dir / "index_benchmark_latency_recall.png"),
            "n_questions": len(questions), "n_repeats": repeats}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _plot_benchmark(summary_path: Path, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for family in ("flat", "ivf", "hnsw", "pq"):
        selected_rows = [row for row in rows if row["family"] == family]
        ax.scatter([float(row["p95_latency_ms"]) for row in selected_rows],
                   [float(row["recall_at_10"]) for row in selected_rows],
                   label=family, s=[90 if row["selected_for_rag"] == "True" else 50 for row in selected_rows])
        for row in selected_rows:
            setting = json.loads(row["settings_json"])
            if family == "flat":
                label, offset = "Flat", (5, 4)
            elif family == "ivf":
                label, offset = f"IVF {setting['nlist']}/{setting['nprobe']}", (5, 4)
            elif family == "hnsw":
                label = f"HNSW M{setting['m']}/ef{setting['ef_search']}"
                offset = (5, -12) if setting["ef_search"] == 64 else (5, 4)
            else:
                label, offset = f"PQ M{setting['m']}/{setting['nlist']}/{setting['nprobe']}", (5, 4)
            ax.annotate(label, (float(row["p95_latency_ms"]), float(row["recall_at_10"])),
                        xytext=offset, textcoords="offset points", fontsize=8)
    ax.set_xlabel("p95 query latency (ms)")
    ax.set_ylabel("Recall@10 vs flat ground truth")
    ax.set_title("FAISS index latency and recall on the tuning split")
    ax.grid(alpha=0.25)
    ax.legend()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
