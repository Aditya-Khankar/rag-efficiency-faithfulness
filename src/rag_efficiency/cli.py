from __future__ import annotations

import argparse
import json

from .config import load_config
from .data import embed_corpus, prepare_dataset
from .generation import analyze_step3, plan_step3, run_step3
from .index_benchmark import benchmark_indexes
from .position_bias import analyze_step4, plan_step4, run_step4
from .claim_verifier import (evaluate_step5_labels, label_step5_with_gemini,
                             label_step5_with_groq, plan_step5,
                             prepare_label_sheet1, run_step5)
from .complexity_controller import (
    evaluate_step6_controller,
    fit_step6_controller,
    plan_step6,
    run_step6_tuning,
    score_step6_tuning,
)
from .reporting import build_step8_report, plan_step8


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-exp")
    parser.add_argument("command", choices=["prepare-data", "embed-corpus", "step1", "step2", "step3-plan", "step3-run", "step3-analyze", "step4-plan", "step4-run", "step4-analyze", "step5-plan", "step5-run", "step5-sheet", "step5-groq-labels", "step5-gemini-labels", "step5-evaluate-labels", "step6-plan", "step6-run", "step6-score", "step6-fit", "step6-evaluate", "step8-plan", "step8-report"])
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--max-api-calls", type=int,
                        help="Hard cap for hosted-model requests in a run command; review the matching plan first")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command in {"prepare-data", "step1"}:
        print(json.dumps(prepare_dataset(config), indent=2))
    if args.command in {"embed-corpus", "step1"}:
        print(json.dumps(embed_corpus(config), indent=2))
    if args.command == "step2":
        print(json.dumps(benchmark_indexes(config), indent=2))
    if args.command == "step3-plan":
        print(json.dumps(plan_step3(config), indent=2))
    if args.command == "step3-run":
        if args.max_api_calls is None:
            parser.error("step3-run requires --max-api-calls after reviewing step3-plan and the active model quota")
        print(json.dumps(run_step3(config, max_api_calls=args.max_api_calls), indent=2))
    if args.command == "step3-analyze":
        print(json.dumps(analyze_step3(config), indent=2))
    if args.command == "step4-plan":
        print(json.dumps(plan_step4(config), indent=2))
    if args.command == "step4-run":
        if args.max_api_calls is None:
            parser.error("step4-run requires --max-api-calls after reviewing step4-plan and the active model quota")
        print(json.dumps(run_step4(config, max_api_calls=args.max_api_calls), indent=2))
    if args.command == "step4-analyze":
        print(json.dumps(analyze_step4(config), indent=2))
    if args.command == "step5-plan":
        print(json.dumps(plan_step5(config), indent=2))
    if args.command == "step5-run":
        print(json.dumps(run_step5(config), indent=2))
    if args.command == "step5-sheet":
        print(json.dumps(prepare_label_sheet1(config), indent=2))
    if args.command == "step5-groq-labels":
        print(json.dumps(label_step5_with_groq(config), indent=2))
    if args.command == "step5-gemini-labels":
        print(json.dumps(label_step5_with_gemini(config, max_api_calls=args.max_api_calls or 20), indent=2))
    if args.command == "step5-evaluate-labels":
        print(json.dumps(evaluate_step5_labels(config), indent=2))
    if args.command == "step6-plan":
        print(json.dumps(plan_step6(config), indent=2))
    if args.command == "step6-run":
        if args.max_api_calls is None:
            parser.error("step6-run requires --max-api-calls after reviewing step6-plan and the active model quota")
        print(json.dumps(run_step6_tuning(config, args.max_api_calls), indent=2))
    if args.command == "step6-score":
        print(json.dumps(score_step6_tuning(config), indent=2))
    if args.command == "step6-fit":
        print(json.dumps(fit_step6_controller(config), indent=2))
    if args.command == "step6-evaluate":
        print(json.dumps(evaluate_step6_controller(config), indent=2))
    if args.command == "step8-plan":
        print(json.dumps(plan_step8(config), indent=2))
    if args.command == "step8-report":
        print(json.dumps(build_step8_report(config), indent=2))


if __name__ == "__main__":
    main()
