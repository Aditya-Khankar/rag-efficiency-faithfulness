from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path
from typing import Any


START_MARKER = "<!-- GENERATED RESULTS START -->"
END_MARKER = "<!-- GENERATED RESULTS END -->"


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plan_step8(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    out = root / config["artifacts"]["results_dir"]
    expected_q = int(config["data"]["eval_questions"])
    expected = {
        "Step 1 dataset summary": ("step1_data_summary.csv", None),
        "Step 2 benchmark summary": ("index_benchmark_summary.csv", 10),
        "Step 3 generated answers": ("rag_answers_raw.csv", expected_q * 4),
        "Step 4 position answers": ("step4_position_answers.csv", expected_q * 8),
        "Step 4 position summary": ("step4_order_summary.csv", 8),
        "Step 5 answer scores": ("step5_answer_scores.csv", expected_q * 12),
        "Step 5 human-label evaluation": ("step5_label_evaluation_rows.csv", int(config["labeling"]["step5_sample_size"])),
        "Step 6 controller summary": ("step6_controller_summary.csv", 5),
        "Step 6 controller evaluation rows": ("step6_controller_eval_rows.csv", expected_q),
    }
    checks: list[dict[str, Any]] = []
    for name, (filename, count) in expected.items():
        found = len(_rows(out / filename))
        exists = (out / filename).exists()
        passed = (exists and found > 0) if count is None else (exists and found == count)
        checks.append({"artifact": name, "path": filename, "expected_rows": count,
                       "found_rows": found, "ready": passed})
    return {"ready": all(item["ready"] for item in checks), "checks": checks,
            "api_calls_made": 0}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _plot_artifacts(out: Path, step3: list[dict[str, str]],
                    step4: list[dict[str, str]], step6: list[dict[str, str]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created: list[str] = []
    families = ("flat", "ivf", "hnsw", "pq")
    em = [_mean([float(row["exact_match"]) for row in step3 if row["index_family"] == family]) for family in families]
    f1 = [_mean([float(row["token_f1"]) for row in step3 if row["index_family"] == family]) for family in families]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(families))
    ax.bar([i - .18 for i in x], em, width=.36, label="Exact match")
    ax.bar([i + .18 for i in x], f1, width=.36, label="Token F1")
    ax.set_xticks(list(x), [family.upper() for family in families])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.legend()
    fig.tight_layout()
    path = out / "step3_quality_by_index.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)

    order_rows = [row for row in step4 if row["condition"] != "original"]
    labels = [row["condition"].replace("_", " ") for row in order_rows]
    order_f1 = [float(row["token_f1"]) for row in order_rows]
    flips = [float(row["answer_flip_rate_vs_original"]) for row in order_rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(labels)), order_f1, marker="o", label="Token F1")
    ax.plot(range(len(labels)), flips, marker="s", label="Answer flip rate")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    path = out / "step4_position_effects.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)

    fig, ax = plt.subplots(figsize=(6, 4))
    for row in step6:
        ax.scatter(float(row["mean_retrieval_p95_latency_ms"]), float(row["faithfulness"]),
                   label=row["policy"])
        ax.annotate(row["policy"], (float(row["mean_retrieval_p95_latency_ms"]), float(row["faithfulness"])),
                    xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mean selected-index retrieval p95 (ms)")
    ax.set_ylabel("Faithful answer rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path = out / "step6_latency_faithfulness.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(path.name)
    return created


def build_step8_report(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    root = root.resolve()
    readiness = plan_step8(config, root)
    if not readiness["ready"]:
        missing = [item for item in readiness["checks"] if not item["ready"]]
        raise RuntimeError(f"Final report prerequisites are incomplete: {missing}")
    out = root / config["artifacts"]["results_dir"]
    step3 = _rows(out / "rag_answers_raw.csv")
    step4 = _rows(out / "step4_order_summary.csv")
    step5 = _rows(out / "step5_label_evaluation_rows.csv")
    step6 = _rows(out / "step6_controller_summary.csv")
    step6_eval = _rows(out / "step6_controller_eval_rows.csv")
    step6_policy = json.loads((out / "step6_controller_policy.json").read_text(encoding="utf-8"))
    step2 = _rows(out / "index_benchmark_summary.csv")
    model_ids = {row["model_id"] for row in step3}
    if len(model_ids) != 1:
        raise ValueError(f"Step 3 results mix model IDs: {sorted(model_ids)}")
    families = ("flat", "ivf", "hnsw", "pq")
    quality = {
        family: {
            "n": sum(row["index_family"] == family for row in step3),
            "exact_match": _mean([float(row["exact_match"]) for row in step3 if row["index_family"] == family]),
            "token_f1": _mean([float(row["token_f1"]) for row in step3 if row["index_family"] == family]),
        } for family in families
    }
    verifier_metrics: dict[str, dict[str, float | int]] = {}
    for method, key in (("NLI verifier", "nli_supported"), ("Token-overlap baseline", "token_overlap_supported")):
        tp = sum(row[key] == "True" and row["reference_label"] == "supported" for row in step5)
        fp = sum(row[key] == "True" and row["reference_label"] == "unsupported" for row in step5)
        fn = sum(row[key] != "True" and row["reference_label"] == "supported" for row in step5)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        verifier_metrics[method] = {"n": len(step5), "precision": precision, "recall": recall, "f1": f1}
    route_counts: dict[str, int] = {}
    for row in step6_eval:
        family = row["controller_family"]
        route_counts[family] = route_counts.get(family, 0) + 1
    route_text = ", ".join(f"{family.upper()}: {count}" for family, count in sorted(route_counts.items()))

    lines = [
        "## Results (generated from saved CSVs)", "",
        f"Gemini model: `{next(iter(model_ids))}`. Step 3 includes {len(step3)} answer-condition rows.", "",
        "### Answer quality", "", "| Index | Questions | Exact match | Token F1 |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(f"| {family.upper()} | {quality[family]['n']} | {quality[family]['exact_match']:.3f} | {quality[family]['token_f1']:.3f} |"
                 for family in families)
    lines.extend(["", "### Retrieval benchmark", "", "| Index | Recall@10 | p95 query latency (ms) |", "|---|---:|---:|"])
    for row in step2:
        if row["selected_for_rag"] == "True":
            lines.append(f"| {row['family'].upper()} | {float(row['recall_at_10']):.3f} | {float(row['p95_latency_ms']):.3f} |")
    lines.extend(["", "### Position bias", "", "| Order | n | Flip rate | Token F1 change vs original | 95% CI |",
                  "|---|---:|---:|---:|---:|"])
    for row in step4:
        lines.append(f"| {row['condition']} | {row['questions']} | {float(row['answer_flip_rate_vs_original']):.3f} | "
                     f"{float(row['token_f1_delta_vs_original']):+.3f} | "
                     f"[{float(row['token_f1_delta_ci_low']):+.3f}, {float(row['token_f1_delta_ci_high']):+.3f}] |")
    lines.extend(["", "### Claim verifier", "", "| Method | n | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"])
    for name, metrics in verifier_metrics.items():
        lines.append(f"| {name} | {metrics['n']} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1']:.3f} |")
    lines.extend(["", "### Complexity-based routing", "", "| Policy | n | Faithfulness | Retrieval p95 (ms) |",
                  "|---|---:|---:|---:|"])
    for row in step6:
        lines.append(f"| {row['policy']} | {row['questions']} | {float(row['faithfulness']):.3f} | "
                     f"{float(row['mean_retrieval_p95_latency_ms']):.3f} |")
    controller_row = next(row for row in step6 if row["policy"] == "complexity_controller")
    lines.extend(["", f"Fitted route threshold: {int(step6_policy['threshold'])}; held-out route counts: {route_text}."])
    if len(route_counts) == 1:
        sole_family = next(iter(route_counts)).upper()
        lines.append(
            f"The router did not improve over fixed {sole_family} and did not switch between indexes; this is a null result."
        )
    best_answer_family = max(families, key=lambda family: quality[family]["token_f1"])
    nli_m = verifier_metrics["NLI verifier"]
    cv_bullets = [
        f"Evaluated RAG answer quality on 300 HotpotQA questions across four FAISS index families; "
        f"{best_answer_family.upper()} achieved token F1 {quality[best_answer_family]['token_f1']:.3f} "
        f"and exact match {quality[best_answer_family]['exact_match']:.3f}.",
        f"Evaluated complexity-based routing on 300 held-out questions; the fitted rule selected "
        f"{route_text} (threshold {int(step6_policy['threshold'])}) with faithfulness "
        f"{float(controller_row['faithfulness']):.3f} and index-query retrieval p95 "
        f"{float(controller_row['mean_retrieval_p95_latency_ms']):.3f} ms, a null result that did not improve over fixed IVF.",
    ]
    nli_tp = sum(row["nli_supported"] == "True" and row["reference_label"] == "supported" for row in step5)
    nli_fn = sum(row["nli_supported"] != "True" and row["reference_label"] == "supported" for row in step5)
    nli_ref_sup = sum(row["reference_label"] == "supported" for row in step5)
    nli_ref_unsup = sum(row["reference_label"] == "unsupported" for row in step5)
    lines.extend(["", "### Limitations", "",
                  "- Results use HotpotQA distractor and one pinned generation model (`gemini-3.1-flash-lite`).",
                  f"- Faithfulness uses a local NLI verifier evaluated on a small {len(step5)}-answer human-labeled sample "
                  f"({nli_ref_sup} supported, {nli_ref_unsup} unsupported); low recall ({nli_m['recall']:.3f}) reflects "
                  f"{nli_fn} false rejections of human-supported answers ({nli_tp}/{nli_ref_sup} supported caught).",
                  "- Retrieval latency is measured index-query p95 and excludes hosted answer-generation latency.",
                  "- Claims are split at sentence and semicolon boundaries; NLI compares each claim with passages separately.",
                  "", "### CV bullets", "", *[f"- {item}" for item in cv_bullets]])
    lines.extend(["", "### Generated plots", "", "- `outputs/step3_quality_by_index.png`",
                  "- `outputs/step4_position_effects.png`", "- `outputs/step6_latency_faithfulness.png`", ""])
    generated = "\n".join(lines)
    report_md = out / "one_page_writeup.md"
    report_md.write_text(generated, encoding="utf-8")
    (out / "cv_bullets.md").write_text("\n".join(f"- {item}" for item in cv_bullets) + "\n", encoding="utf-8")
    readme = root / "README.md"
    current = readme.read_text(encoding="utf-8")
    replacement = f"{START_MARKER}\n{generated}\n{END_MARKER}"
    if START_MARKER in current and END_MARKER in current:
        left = current.index(START_MARKER)
        right = current.index(END_MARKER, left) + len(END_MARKER)
        current = current[:left] + replacement + current[right:]
    else:
        current = current.rstrip() + "\n\n" + replacement + "\n"
    readme.write_text(current, encoding="utf-8")
    plots = _plot_artifacts(out, step3, step4, step6)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = out / "rag_experiment_one_page.pdf"
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.96, "RAG Efficiency vs Faithfulness", fontsize=18, weight="bold", va="top")
    text = generated.replace("## Results (generated from saved CSVs)", "").replace("### ", "\n")
    wrapped = "\n".join(textwrap.fill(line, width=96) if line and not line.startswith("|") else line
                          for line in text.splitlines())
    fig.text(0.08, 0.92, wrapped, fontsize=8.0, va="top", family="monospace", linespacing=1.12)
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    return {"readme": str(readme), "writeup_markdown": str(report_md),
            "writeup_pdf": str(pdf_path), "plots": plots}
