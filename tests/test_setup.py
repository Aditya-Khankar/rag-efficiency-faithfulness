from pathlib import Path
import json
import pytest
import numpy as np

from rag_efficiency.config import load_config
from rag_efficiency.data import prepare_dataset
from rag_efficiency.generation import answer_scores, normalize_answer
from rag_efficiency.position_bias import _bootstrap_mean_ci, _make_order_prompt, _order_variants, _prompt_hash, run_step4
from rag_efficiency.claim_verifier import _binary_metrics, _entailment_label_index, split_claims
from rag_efficiency.complexity_controller import complexity_features
from rag_efficiency.reporting import plan_step8
from rag_efficiency.gemini_jobs import run_gemini_prompt_map


ROOT = Path(__file__).resolve().parents[1]


def test_config_has_fixed_cpu_models_and_split_sizes():
    config = load_config(ROOT / "config" / "experiment.yaml")
    assert config["data"]["eval_questions"] == 300
    assert config["data"]["tuning_questions"] == 100
    assert config["data"]["corpus_source_questions"] == 3000
    assert config["embeddings"]["model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert config["embeddings"]["device"] == "cpu"
    assert config["nli"]["model"] == "cross-encoder/nli-deberta-v3-base"
    assert config["nli"]["device"] == "cpu"
    assert config["index"]["latency_repeats"] >= 5


def test_generation_model_and_determinism_are_pinned_in_config():
    config = load_config(ROOT / "config" / "experiment.yaml")
    assert config["generation"]["provider"] == "google-ai-studio"
    assert config["generation"]["temperature"] == 0
    assert config["generation"]["model_id"] == "gemini-3.1-flash-lite"
    assert config["generation"]["api_key_env"] == "GEMINI_API_KEY"
    assert config["generation"]["api_version"] == "v1beta"
    assert config["generation"]["active_rate_limits"] == {
        "rpm": 15, "tpm": 250000, "rpd": 500, "checked_date": "2026-12-31",
    }
    assert config["generation"]["target_rpm"] == 14
    assert config["generation"]["initial_rpm_cooldown_seconds"] == 65


def test_answer_normalization_and_hotpot_token_f1():
    assert normalize_answer("The Sylvia Pankhurst!") == "sylvia pankhurst"
    assert answer_scores("The Sylvia Pankhurst!", "Sylvia Pankhurst") == (1.0, 1.0)
    exact_match, token_f1 = answer_scores("Sylvia", "Sylvia Pankhurst")
    assert exact_match == 0.0
    assert token_f1 == pytest.approx(2 / 3)


def test_position_orders_change_order_only_and_are_deterministic():
    passages = [
        {"id": "a", "title": "Support A", "text": "evidence a"},
        {"id": "b", "title": "Other B", "text": "evidence b"},
        {"id": "c", "title": "Support C", "text": "evidence c"},
    ]
    variants = _order_variants("q1", passages, {"support a", "support c"}, 99)
    assert [row[0] for row in variants] == [
        "original", "random_1", "random_2", "random_3", "random_4", "random_5", "gold_first", "gold_last"
    ]
    original_ids = [item["id"] for item in passages]
    for _condition, _seed, ordered, _gold, _count in variants:
        assert sorted(item["id"] for item in ordered) == sorted(original_ids)
        assert {item["id"]: item["text"] for item in ordered} == {item["id"]: item["text"] for item in passages}
    assert [item["id"] for item in variants[-2][2]] == ["a", "c", "b"]
    assert [item["id"] for item in variants[-1][2]] == ["b", "a", "c"]
    assert variants == _order_variants("q1", passages, {"support a", "support c"}, 99)


def test_position_prompt_uses_neutral_order_wording_and_own_version():
    config = load_config(ROOT / "config" / "experiment.yaml")
    passages = [{"id": "p", "title": "Title", "text": "Body"}]
    prompt = _make_order_prompt("Question?", passages)
    assert "Passages (in the supplied order):" in prompt
    from rag_efficiency.position_bias import ORDER_PROMPT_VERSION
    from rag_efficiency.generation import SYSTEM_INSTRUCTION
    import hashlib
    import json
    payload = json.dumps({
        "prompt_version": ORDER_PROMPT_VERSION,
        "model_id": config["generation"]["model_id"],
        "temperature": config["generation"]["temperature"],
        "max_output_tokens": config["generation"]["max_output_tokens"],
        "system_instruction": SYSTEM_INSTRUCTION,
        "prompt": prompt,
    }, sort_keys=True, ensure_ascii=False)
    assert _prompt_hash(config, prompt, ORDER_PROMPT_VERSION) == hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_step4_zero_call_run_materializes_cache_without_api(tmp_path, monkeypatch):
    import csv
    import json

    results = tmp_path / "outputs"
    processed = tmp_path / "data" / "processed"
    results.mkdir(parents=True)
    processed.mkdir(parents=True)
    (results / "rag_answers_raw.csv").write_text(
        "question_id,question,gold_answer,index_family,index_setting_id,retrieved_passages_json,"
        "answer,exact_match,token_f1,prompt_hash,model_id,run_date\n", encoding="utf-8"
    )
    (processed / "eval_questions.jsonl").write_text(
        json.dumps({"id":"q1", "question":"Q?", "answer":"A", "supporting_facts":[]}) + "\n",
        encoding="utf-8",
    )
    manifest_path = results / "step4_order_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "question_id", "condition", "condition_seed", "gold_in_top_k", "gold_passage_count",
            "ordered_passage_ids_json", "retrieved_passages_json", "prompt_hash", "prompt",
        ])
        writer.writeheader()
        writer.writerow({
            "question_id":"q1", "condition":"original", "condition_seed":"", "gold_in_top_k":"false",
            "gold_passage_count":0, "ordered_passage_ids_json":"[]", "retrieved_passages_json":"[]",
            "prompt_hash":"uncached", "prompt":"prompt",
        })
    monkeypatch.setattr("rag_efficiency.position_bias.plan_step4", lambda *_args: {"manifest_csv": str(manifest_path)})
    config = {
        "artifacts":{"results_dir":"outputs", "processed_dir":"data/processed"},
        "data":{"eval_questions":1},
        "generation":{"model_id":"test-model", "active_rate_limits":{"rpd":500}},
    }
    result = run_step4(config, max_api_calls=0, root=tmp_path)
    assert result["api_calls_made"] == 0
    assert result["rows_written"] == 0
    assert result["remaining_prompts"] == 1
    assert (results / "step4_position_answers.csv").exists()


def test_step4_bootstrap_interval_is_deterministic_and_contains_mean():
    values = [-0.2, 0.0, 0.1, 0.3, 0.4]
    first = _bootstrap_mean_ci(values, seed=12, replicates=500)
    second = _bootstrap_mean_ci(values, seed=12, replicates=500)
    assert first == second
    assert first[0] <= sum(values) / len(values) <= first[1]


def test_claim_splitter_abstentions_and_binary_metrics():
    assert split_claims("The answer is A. It was founded in 1890.") == [
        "The answer is A.", "It was founded in 1890."
    ]
    assert split_claims("not enough information") == []
    assert _binary_metrics([True, False, True], [True, True, False]) == {
        "n": 3, "tp": 1, "fp": 1, "fn": 1,
        "precision": 0.5, "recall": 0.5, "f1": 0.5,
    }


def test_entailment_label_is_resolved_from_model_config():
    class Config:
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
    class Model:
        config = Config()
    assert _entailment_label_index(Model()) == 1


def test_complexity_features_are_deterministic_and_text_based():
    simple = complexity_features("Who directed Jaws?")
    complex_question = complexity_features(
        "Which two films were made by both Steven Spielberg and George Lucas, and which came later?"
    )
    assert simple == complexity_features("Who directed Jaws?")
    assert complex_question["token_count"] > simple["token_count"]
    assert complex_question["bridge_or_comparison"] == 1
    assert complex_question["complexity_score"] > simple["complexity_score"]


def test_final_report_plan_lists_missing_artifacts_without_calls(tmp_path):
    config = {
        "artifacts":{"results_dir":"outputs"},
        "data":{"eval_questions":300},
        "labeling":{"step5_sample_size":50},
    }
    plan = plan_step8(config, root=tmp_path)
    assert plan["ready"] is False
    assert plan["api_calls_made"] == 0
    assert len(plan["checks"]) == 9


def test_generic_gemini_job_zero_cap_needs_no_key_or_api(tmp_path):
    config = {
        "artifacts":{"results_dir":"outputs"},
        "generation":{"active_rate_limits":{"rpd":500}},
    }
    result = run_gemini_prompt_map(config, tmp_path, {"hash":"prompt"}, 0, "test")
    assert result == {"api_calls_made":0, "successful_responses":0,
                      "remaining_prompts":1, "error_types":[]}


def test_prepare_dataset_keeps_splits_disjoint_and_support_in_corpus(tmp_path, monkeypatch):
    config = {
        "project": {"seed": 7},
        "data": {
            "hub_dataset_id": "hotpotqa/hotpot_qa", "hub_config": "distractor", "hub_revision": "test-revision",
            "eval_questions": 2, "tuning_questions": 1,
            "corpus_source_questions": 4, "corpus_background_train_questions": 1,
        },
        "artifacts": {"raw_dir": "data/raw", "processed_dir": "data/processed"},
    }
    train = [{
        "_id": "train-1", "question": "training question", "answer": "A",
        "id": "train-1", "context": {"title": ["Train title"], "sentences": [["Train text"]]},
        "supporting_facts": {"title": [], "sent_id": []},
    }]
    dev = []
    for idx in range(3):
        title = f"Support {idx}"
        dev.append({
            "id": f"dev-{idx}", "question": f"question {idx}", "answer": f"answer {idx}",
            "context": {"title": [title, f"Distractor {idx}"],
                        "sentences": [[f"evidence {idx}"], ["irrelevant text"]]},
            "supporting_facts": {"title": [title], "sent_id": [0]},
        })
    monkeypatch.setattr("rag_efficiency.data.HfApi", lambda: None)
    monkeypatch.setattr("rag_efficiency.data.load_dataset", lambda _dataset, _config, split, **_kwargs:
                        iter(train if split == "train" else dev))

    manifest = prepare_dataset(config, root=tmp_path)
    assert manifest["eval_questions"] == 2
    assert manifest["tuning_questions"] == 1
    assert manifest["corpus_source_questions"] == 4
    assert manifest["eval_tuning_ids_disjoint"] is True
    assert manifest["all_eval_support_titles_in_corpus"] is True


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "dataset_manifest.json").exists(),
                    reason="run Step 1 data preparation first")
def test_built_dataset_artifacts_have_expected_counts_and_support():
    processed = ROOT / "data" / "processed"
    manifest = json.loads((processed / "dataset_manifest.json").read_text(encoding="utf-8"))
    eval_rows = [json.loads(line) for line in (processed / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    tuning_rows = [json.loads(line) for line in (processed / "tuning_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    corpus = [json.loads(line) for line in (processed / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    corpus_titles = {doc["title"] for doc in corpus}
    assert len(eval_rows) == manifest["eval_questions"] == 300
    assert len(tuning_rows) == manifest["tuning_questions"] == 100
    assert len(corpus) == manifest["unique_passages"] == 28600
    assert len({row["id"] for row in eval_rows} & {row["id"] for row in tuning_rows}) == 0
    assert all(title in corpus_titles for row in eval_rows for title, _ in row["supporting_facts"])


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "embedding_manifest.json").exists(),
                    reason="run Step 1 CPU embedding first")
def test_built_embeddings_match_corpus_and_are_normalized():
    processed = ROOT / "data" / "processed"
    corpus = [json.loads(line) for line in (processed / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((processed / "embedding_manifest.json").read_text(encoding="utf-8"))
    ids = json.loads((processed / "passage_ids.json").read_text(encoding="utf-8"))
    vectors = np.load(processed / "passage_embeddings.npy", mmap_mode="r", allow_pickle=False)
    assert vectors.shape == (len(corpus), 384)
    assert vectors.shape[0] == manifest["rows"] == len(ids)
    assert manifest["dimensions"] == 384 and manifest["dtype"] == "float32"
    assert ids == [item["id"] for item in corpus]
    norms = np.linalg.norm(vectors, axis=1)
    assert np.isfinite(vectors).all()
    assert np.allclose(norms, 1.0, atol=1e-4)


@pytest.mark.skipif(not (ROOT / "outputs" / "index_benchmark_summary.csv").exists(),
                    reason="run Step 2 index benchmark first")
def test_flat_recall_is_exact_and_candidate_benchmark_is_complete():
    import csv

    summary_path = ROOT / "outputs" / "index_benchmark_summary.csv"
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    flat = next(row for row in rows if row["family"] == "flat")
    assert float(flat["recall_at_1"]) == 1.0
    assert float(flat["recall_at_5"]) == 1.0
    assert float(flat["recall_at_10"]) == 1.0
    assert len(rows) == 10
    assert all(int(row["n_queries"]) == 100 and int(row["n_repeats"]) >= 5 for row in rows)
    for family in ("ivf", "hnsw", "pq"):
        family_rows = [row for row in rows if row["family"] == family]
        assert len(family_rows) == 3
        assert sum(row["selected_for_rag"] == "True" for row in family_rows) == 1
    assert (ROOT / "outputs" / "index_benchmark_raw.csv").exists()
    assert (ROOT / "outputs" / "index_benchmark_latency_recall.png").exists()
