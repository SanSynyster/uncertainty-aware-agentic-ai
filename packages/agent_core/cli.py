"""Command-line interface for the unified investigator."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

from .contracts import ResourceBudget
from .investigator import InvestigationResult, Investigator


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uaai", description="Investigate a question against a local evidence corpus.")
    commands = parser.add_subparsers(dest="command", required=True)
    investigate = commands.add_parser("investigate", help="run a bounded evidence investigation")
    investigate.add_argument("question", help="natural-language investigation question")
    investigate.add_argument("--corpus", type=Path, default=Path("examples/investigation_corpus.json"))
    investigate.add_argument("--strategy", choices=("fixed", "iterative", "initial_only",
        "ordinary_continuation", "entity_conditioned", "adaptive_requirement_guided"), default="iterative",
        help="fixed/iterative preserve historical policies; initial_only, ordinary_continuation and "
             "entity_conditioned use the shared direct-answer reader")
    investigate.add_argument("--model", default=None,
        help="local reader model; defaults to qwen3:8b for direct-reader strategies, qwen3:4b otherwise")
    investigate.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    investigate.add_argument("--fixed-retrieval-size", type=int, default=5)
    investigate.add_argument("--initial-retrieval-size", type=int, default=5)
    investigate.add_argument("--max-follow-up-retrievals", type=int, choices=range(0, 9), default=2)
    investigate.add_argument("--follow-up-retrieval-size", type=int, default=5)
    investigate.add_argument("--entity-initial-retrieval-size", type=int, default=None,
        help="initial passage count for entity_conditioned; default 8")
    investigate.add_argument("--entity-follow-up-passages", type=int, choices=range(0, 4), default=None,
        help="maximum unique additional passages for entity_conditioned; default 3")
    investigate.add_argument("--entity-retrieval-policy", choices=("ordinary", "entity_conditioned"),
        default="entity_conditioned",
        help="follow-up query policy on the shared direct-reader path; ordinary continues the original question")
    investigate.add_argument("--initial-passages", type=int, default=None,
        help="initial evidence count for direct-reader strategies (default 8; overrides entity-specific alias)")
    investigate.add_argument("--additional-passages", type=int, default=None,
        help="additional unique passages for continuation strategies (default 3; initial_only requires 0)")
    investigate.add_argument("--max-context-records", type=int, default=None,
        help="maximum evidence records retained for a reader call")
    investigate.add_argument("--max-context-bytes", type=int, default=None,
        help="maximum serialized evidence bytes retained for a reader call")
    investigate.add_argument("--max-output-tokens", type=int, default=384,
        help="per-reader-call generation limit (1–384)")
    investigate.add_argument("--max-model-calls", type=int, choices=range(1, 17), default=8)
    investigate.add_argument("--max-operations", type=int, default=None,
                             help="shared retrieval plus model-call budget; defaults to cover the selected bounds")
    investigate.add_argument("--max-tokens", type=int, default=12_000)
    investigate.add_argument("--max-seconds", type=float, default=180)
    investigate.add_argument("--json", action="store_true", dest="json_output")
    evaluate = commands.add_parser("evaluate", help="run a reproducible multi-case evaluation")
    evaluate.add_argument("--config", type=Path, required=True, help="evaluation JSON configuration")
    evaluate.add_argument("--output-dir", type=Path, default=None)
    evaluate.add_argument("--model", default=None)
    evaluate.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    evaluate.add_argument("--limit", type=int, default=None, help="run the first N cases from the frozen selection")
    evaluate.add_argument("--resume", action="store_true", help="continue a compatible interrupted run")
    rescore = commands.add_parser("rescore", help="score preserved execution results without model inference")
    rescore.add_argument("--config", type=Path, required=True, help="the original evaluation JSON configuration")
    rescore.add_argument("--source-dir", type=Path, required=True, help="completed run directory")
    rescore.add_argument("--output-dir", type=Path, default=None, help="new versioned scoring output directory")
    uncertainty = commands.add_parser("uncertainty", help="collect and summarize inference-time uncertainty signals")
    uncertainty_commands = uncertainty.add_subparsers(dest="uncertainty_command", required=True)
    collect = uncertainty_commands.add_parser("collect", help="run resumable primary and repeated generations")
    collect.add_argument("--config", type=Path, required=True, help="uncertainty acquisition JSON configuration")
    collect.add_argument("--output-dir", type=Path, default=None)
    collect.add_argument("--resume", action="store_true")
    collect.add_argument("--limit", type=int, default=None, help="engineering smoke limit, applied before inference")
    summarise = uncertainty_commands.add_parser("summarise", help="recompute features and descriptive summaries offline")
    summarise.add_argument("--run-dir", type=Path, required=True)
    diagnostic = commands.add_parser("candidate-diagnostic", help="run matched candidate-generation prompts on saved evidence")
    diagnostic.add_argument("--primary-ledger", type=Path, required=True)
    diagnostic.add_argument("--output-dir", type=Path, required=True)
    diagnostic.add_argument("--model", default="qwen3:4b")
    diagnostic.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    diagnostic.add_argument("--resume", action="store_true")
    candidate_comparison = commands.add_parser("candidate-comparison", help="run fresh matched fixed versus C2 candidate-first calls")
    candidate_comparison.add_argument("--primary-ledger", type=Path, required=True)
    candidate_comparison.add_argument("--previous-manifest", type=Path, required=True)
    candidate_comparison.add_argument("--output-dir", type=Path, required=True)
    candidate_comparison.add_argument("--model", default="qwen3:4b")
    candidate_comparison.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    candidate_comparison.add_argument("--resume", action="store_true")
    candidate_rescore = commands.add_parser("candidate-rescore", help="rescore preserved candidate diagnostic responses offline")
    candidate_rescore.add_argument("--primary-ledger", type=Path, required=True)
    candidate_rescore.add_argument("--assignments", type=Path, required=True)
    candidate_rescore.add_argument("--output-dir", type=Path, required=True)
    review_export = commands.add_parser("candidate-review-export", help="export blinded candidate correctness review cases")
    review_export.add_argument("--assignments", dest="assignments", type=Path, required=True,
                               help="versioned scored_assignments-v2.jsonl; raw execution ledgers are rejected")
    review_export.add_argument("--output", type=Path, required=True)
    minimal = commands.add_parser("candidate-minimal", help="run the minimal candidate contract on saved evidence")
    minimal.add_argument("--primary-ledger", type=Path, required=True)
    minimal.add_argument("--selection", type=Path, required=True, help="JSON file containing selected question_ids")
    minimal.add_argument("--output-dir", type=Path, required=True)
    minimal.add_argument("--model", default="qwen3:4b")
    minimal.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    minimal.add_argument("--resume", action="store_true")
    minimal.add_argument("--max-new-calls", type=int, default=None)
    minimal_rescore = commands.add_parser("candidate-minimal-rescore", help="rescore saved minimal-candidate outputs offline")
    minimal_rescore.add_argument("--primary-ledger", type=Path, required=True)
    minimal_rescore.add_argument("--assignments", type=Path, required=True)
    minimal_rescore.add_argument("--output-dir", type=Path, required=True)
    minimal_compare = commands.add_parser("candidate-minimal-compare", help="pair minimal candidates against saved A and C2 scores")
    minimal_compare.add_argument("--historical-scored", type=Path, required=True)
    minimal_compare.add_argument("--minimal-scored", type=Path, required=True)
    minimal_compare.add_argument("--output", type=Path, required=True)
    models = commands.add_parser("support-models", help="fit exploratory development-only evidence-support models")
    models.add_argument("--observations", type=Path, required=True)
    models.add_argument("--corpus-dir", type=Path, required=True)
    models.add_argument("--output-dir", type=Path, required=True)
    requirements = commands.add_parser("requirements", help="acquire and model question information-requirement features")
    requirement_commands = requirements.add_subparsers(dest="requirements_command", required=True)
    requirement_collect = requirement_commands.add_parser("collect", help="resume decomposition and evidence-coverage calls")
    requirement_collect.add_argument("--primary-ledger", type=Path, required=True)
    requirement_collect.add_argument("--output-dir", type=Path, required=True)
    requirement_collect.add_argument("--model", default="qwen3:4b")
    requirement_collect.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    requirement_collect.add_argument("--limit", type=int, default=None, help="deterministic engineering smoke limit")
    requirement_collect.add_argument("--resume", action="store_true")
    simple_collect = requirement_commands.add_parser("simple-collect", help="acquire simplified requirements on saved evidence")
    simple_collect.add_argument("--primary-ledger", type=Path, required=True)
    simple_collect.add_argument("--output-dir", type=Path, required=True)
    simple_collect.add_argument("--question-ids", type=Path, help="JSON array of IDs; defaults to all completed development cases")
    simple_collect.add_argument("--seed-from", type=Path, help="compatible completed simplified acquisition to reuse")
    simple_collect.add_argument("--model", default="qwen3:4b")
    simple_collect.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    simple_collect.add_argument("--limit", type=int,
        help="maximum new provider calls this invocation; compatible with a larger resumed limit")
    simple_collect.add_argument("--resume", action="store_true")
    simple_models = requirement_commands.add_parser("simple-models", help="compare simplified support signals on grouped development folds")
    simple_models.add_argument("--observations", type=Path, required=True)
    simple_models.add_argument("--primary-ledger", type=Path, required=True)
    simple_models.add_argument("--original-features", type=Path, required=True)
    simple_models.add_argument("--recovered-features", type=Path, required=True)
    simple_models.add_argument("--simplified-features", type=Path, required=True)
    simple_models.add_argument("--corpus-dir", type=Path, required=True)
    simple_models.add_argument("--output-dir", type=Path, required=True)
    requirement_models = requirement_commands.add_parser("models", help="fit grouped development-only support models")
    requirement_models.add_argument("--observations", type=Path, required=True)
    requirement_models.add_argument("--features", type=Path, required=True)
    requirement_models.add_argument("--corpus-dir", type=Path, required=True)
    requirement_models.add_argument("--output-dir", type=Path, required=True)
    requirement_review = requirement_commands.add_parser("review-export", help="export an unlabelled development-only decomposition review packet")
    requirement_review.add_argument("--primary-ledger", type=Path, required=True)
    requirement_review.add_argument("--decompositions", type=Path, required=True)
    requirement_review.add_argument("--output", type=Path, required=True)
    requirement_review.add_argument("--key", type=Path, required=True)
    requirement_review.add_argument("--sample-size", type=int, default=20)
    return parser


def render_human(result: InvestigationResult) -> str:
    lines = [f"Question: {result.question}", f"Strategy: {result.strategy}", "", "Trace:"]
    for event in result.trace.events:
        details = event.reason_code or event.outcome_code or event.explanation
        lines.append(f"  [{event.iteration}] {event.event}: {event.purpose or event.actor}"
                     + (f" — {details}" if details else ""))
        for passage in event.passages:
            lines.append(f"      {passage}")
    lines.extend(["", f"Decision: {result.decision}"])
    if result.answer:
        lines.append(f"Answer: {result.answer}")
    else:
        lines.append(f"Reason: {result.reason or result.reason_code}")
    lines.append("Claims:")
    for claim in result.claims:
        lines.append(
            f"  citations_present={claim.citations_present}; citation_ids_valid={claim.citation_ids_valid}; "
            f"citations_visible={claim.citations_visible}; semantic_support={claim.semantic_support.value}: {claim.text}"
        )
    lines.append(f"Resources: {json.dumps(dict(result.resource_usage), sort_keys=True)}")
    lines.append("Model-reported uncertainty: " + (
        "unavailable" if result.model_reported_uncertainty is None
        else json.dumps({**dict(result.model_reported_uncertainty), "calibrated": False}, sort_keys=True)
    ))
    lines.append(f"Prompt identity: {json.dumps(dict(result.prompt_identity), sort_keys=True)}")
    lines.append(f"Execution configuration: {json.dumps(dict(result.execution_configuration), sort_keys=True)}")
    lines.append("Structured evidence:")
    for item in result.evidence:
        visible_calls = item.get("model_visible_in_calls", item.get("visible_in_calls", []))
        lines.append(
            f"  {item['evidence_id']} acquired_round={item.get('acquired_round', item.get('acquired_in_round', 'unknown'))} "
            f"visible_calls={visible_calls}: {item['content']}"
        )
    if result.adaptive_details is not None:
        lines.append("Adaptive investigation details:")
        lines.append(json.dumps(dict(result.adaptive_details), indent=2, sort_keys=True))
    lines.append(f"Runtime metadata: {json.dumps(dict(result.runtime_metadata), sort_keys=True)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "rescore":
        return _rescore(args)
    if args.command == "uncertainty":
        return _uncertainty(args)
    if args.command == "candidate-diagnostic":
        from .candidate_diagnostic import run_candidate_diagnostic
        try:
            summary = run_candidate_diagnostic(args.primary_ledger, args.output_dir,
                                               endpoint=args.endpoint, model=args.model, resume=args.resume)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-diagnostic: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "candidate-minimal":
        from .candidate_diagnostic import run_minimal_candidate_diagnostic
        try:
            selection = json.loads(args.selection.read_text(encoding="utf-8"))
            question_ids = selection.get("question_ids") if isinstance(selection, dict) else selection
            if not isinstance(question_ids, list) or not all(isinstance(item, str) for item in question_ids):
                raise ValueError("Selection must be a JSON array or an object with question_ids")
            summary = run_minimal_candidate_diagnostic(args.primary_ledger, question_ids, args.output_dir,
                model=args.model, endpoint=args.endpoint, resume=args.resume, max_new_calls=args.max_new_calls)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-minimal: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "candidate-minimal-rescore":
        from .candidate_diagnostic import rescore_minimal_candidate_diagnostic
        try:
            summary = rescore_minimal_candidate_diagnostic(args.primary_ledger, args.assignments, args.output_dir)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-minimal-rescore: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "candidate-minimal-compare":
        from .candidate_diagnostic import summarise_minimal_candidate_comparison
        try:
            summary = summarise_minimal_candidate_comparison(args.historical_scored,
                args.minimal_scored, args.output)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-minimal-compare: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "candidate-comparison":
        from .candidate_diagnostic import run_candidate_comparison
        try:
            summary = run_candidate_comparison(args.primary_ledger, args.previous_manifest,
                args.output_dir, endpoint=args.endpoint, model=args.model, resume=args.resume)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-comparison: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "candidate-rescore":
        from .candidate_diagnostic import rescore_candidate_diagnostic
        try:
            summary = rescore_candidate_diagnostic(args.primary_ledger, args.assignments, args.output_dir)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-rescore: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"model_inference_performed": False, **summary}, indent=2, sort_keys=True))
        return 0
    if args.command == "candidate-review-export":
        from .candidate_diagnostic import export_blinded_review
        try:
            count = export_blinded_review(args.assignments, args.output)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai candidate-review-export: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"review_cases": count, "output": str(args.output),
                          "condition_and_confidence_hidden": True}, indent=2))
        return 0
    if args.command == "support-models":
        from .support_modeling import run_development_models
        try:
            summary = run_development_models(args.observations, args.corpus_dir, args.output_dir)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai support-models: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary["models"], indent=2, sort_keys=True))
        return 0
    if args.command == "requirements":
        from .structured_requirements import (
            export_requirement_review,
            run_requirement_acquisition,
            run_requirement_support_models,
            run_simplified_requirement_acquisition,
            run_simplified_support_models,
        )
        try:
            if args.requirements_command == "collect":
                summary = run_requirement_acquisition(args.primary_ledger, args.output_dir,
                    model=args.model, endpoint=args.endpoint, limit=args.limit, resume=args.resume)
            elif args.requirements_command == "simple-collect":
                question_ids = None
                if args.question_ids:
                    selected = json.loads(args.question_ids.read_text(encoding="utf-8"))
                    question_ids = selected.get("question_ids") if isinstance(selected, dict) else selected
                    if not isinstance(question_ids, list) or not all(isinstance(item, str) for item in question_ids):
                        raise ValueError("question-ids must be a JSON array or object with question_ids")
                summary = run_simplified_requirement_acquisition(args.primary_ledger, args.output_dir,
                    question_ids=question_ids, model=args.model, endpoint=args.endpoint,
                    limit=args.limit, resume=args.resume, seed_from=args.seed_from)
            elif args.requirements_command == "simple-models":
                summary = run_simplified_support_models(args.observations, args.primary_ledger,
                    args.original_features, args.recovered_features, args.simplified_features,
                    args.corpus_dir, args.output_dir)
            elif args.requirements_command == "models":
                summary = run_requirement_support_models(args.observations, args.features,
                    args.corpus_dir, args.output_dir)
            else:
                count = export_requirement_review(args.primary_ledger, args.decompositions,
                    args.output, args.key, sample_size=args.sample_size)
                summary = {"review_records": count, "output": str(args.output), "key": str(args.key)}
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai requirements: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    try:
        if args.strategy == "adaptive_requirement_guided":
            unsupported = (args.initial_passages is not None or args.additional_passages is not None
                or args.max_context_records is not None or args.max_context_bytes is not None
                or args.entity_initial_retrieval_size is not None
                or args.entity_follow_up_passages is not None)
            if unsupported:
                raise ValueError(
                    "adaptive_requirement_guided retains its historical context and retrieval settings; "
                    "shared direct-reader passage/context options are unsupported"
                )
        if args.strategy in {"fixed", "iterative"} and (
                args.initial_passages is not None or args.additional_passages is not None
                or args.entity_initial_retrieval_size is not None
                or args.entity_follow_up_passages is not None):
            raise ValueError(
                f"direct-reader passage options are unsupported by {args.strategy}; "
                "use its historical retrieval-size options"
            )
        if args.strategy in {"initial_only", "ordinary_continuation"} and (
                args.entity_initial_retrieval_size is not None or args.entity_follow_up_passages is not None):
            raise ValueError(
                "entity-specific passage options require --strategy entity_conditioned; "
                "use --initial-passages and --additional-passages"
            )
        selected_model = args.model or ("qwen3:8b" if args.strategy in {
            "adaptive_requirement_guided", "entity_conditioned", "initial_only",
            "ordinary_continuation"} else "qwen3:4b")
        investigator = Investigator(args.corpus, model=selected_model, endpoint=args.endpoint,
            follow_up_retrieval_size=args.follow_up_retrieval_size,
            max_context_records=(24 if args.max_context_records is None else args.max_context_records),
            max_context_bytes=(12_000 if args.max_context_bytes is None else args.max_context_bytes))
        budget = ResourceBudget(max_tool_calls=(args.max_operations if args.max_operations is not None
                                                else args.max_model_calls + 3 * (args.max_follow_up_retrievals + 1)),
            max_tokens=args.max_tokens, max_seconds=args.max_seconds)
        if args.strategy == "adaptive_requirement_guided":
            result = investigator.investigate_adaptive(args.question,
                initial_retrieval_size=args.initial_retrieval_size,
                max_follow_up_passages=(0 if args.max_follow_up_retrievals == 0
                                        else min(args.follow_up_retrieval_size, 3)), budget=budget,
                max_model_calls=args.max_model_calls, max_output_tokens=args.max_output_tokens)
        elif args.strategy in {"entity_conditioned", "initial_only", "ordinary_continuation"}:
            if args.strategy == "entity_conditioned":
                result = investigator.investigate(args.question, strategy="entity_conditioned", budget=budget,
                    max_reasoning_calls=args.max_model_calls,
                    entity_initial_retrieval_size=(args.initial_passages if args.initial_passages is not None
                        else args.entity_initial_retrieval_size if args.entity_initial_retrieval_size is not None else 8),
                    entity_follow_up_passages=(args.additional_passages if args.additional_passages is not None
                        else args.entity_follow_up_passages if args.entity_follow_up_passages is not None else 3),
                    entity_retrieval_policy=args.entity_retrieval_policy,
                    max_output_tokens=args.max_output_tokens)
            else:
                result = investigator.investigate(args.question, strategy=args.strategy, budget=budget,
                    max_reasoning_calls=args.max_model_calls, initial_passages=args.initial_passages,
                    additional_passages=args.additional_passages, max_output_tokens=args.max_output_tokens)
        else:
            result = investigator.investigate(args.question, strategy=args.strategy, budget=budget,
                fixed_retrieval_size=args.fixed_retrieval_size,
                initial_retrieval_size=args.initial_retrieval_size,
                max_follow_up_retrievals=args.max_follow_up_retrievals,
                max_reasoning_calls=args.max_model_calls, max_output_tokens=args.max_output_tokens)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"uaai: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True) if args.json_output else render_human(result))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .evaluation_runner import (
        STRATEGIES,
        StrategyConfig,
        run_evaluation,
    )

    config_path = args.config.expanduser().resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not isinstance(config.get("dataset"), dict):
            raise ValueError("Evaluation config must contain a dataset object")
        metadata, cases = _load_dataset_from_config(config_path, config)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            cases = cases[:args.limit]
        output = args.output_dir or Path(config.get("output_dir", "evaluations/local_llm_runs/ua002"))
        if not output.is_absolute():
            output = (config_path.parent / output).resolve()
        budget_cfg = config.get("budgets", {})
        requested_strategy_names = config.get("strategy_names")
        if requested_strategy_names is None:
            selected_strategies: tuple[StrategyConfig, ...] = STRATEGIES
        else:
            if not isinstance(requested_strategy_names, list) or any(not isinstance(name, str) for name in requested_strategy_names):
                raise ValueError("strategy_names must be an array of built-in strategy names")
            unknown = set(requested_strategy_names) - {item.name for item in STRATEGIES}
            if unknown:
                raise ValueError(f"Unknown strategy names: {', '.join(sorted(unknown))}")
            selected_strategies = tuple(item for item in STRATEGIES if item.name in requested_strategy_names)
            if not selected_strategies:
                raise ValueError("At least one strategy must be selected")
        summary = run_evaluation(
            metadata, cases, output_dir=output, model=args.model or config.get("model", "qwen3:4b"),
            endpoint=args.endpoint, strategies=selected_strategies,
            max_tokens=int(budget_cfg.get("max_tokens", 12_000)),
            max_seconds=float(budget_cfg.get("max_seconds", 180)),
            max_operations=int(budget_cfg.get("max_operations", 20)),
            resume=args.resume,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        print(f"uaai evaluate: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output_dir": str(output), "completed_assignments": summary["completed_assignments"],
                      "failed_assignments": summary["failed_assignments"],
                      "overall": summary["overall"],
                      "paired_comparisons": summary["paired_comparisons"],
                      "by_strategy": summary["by_strategy"]}, indent=2, sort_keys=True))
    return 0


def _load_dataset_from_config(config_path: Path, config: dict[str, object]):
    from .evaluation_runner import load_case_dataset, load_hotpot_cases, select_synthetic_pilot

    dataset_cfg = config.get("dataset")
    if not isinstance(dataset_cfg, dict):
        raise ValueError("Evaluation config must contain a dataset object")
    if dataset_cfg.get("kind") == "synthetic_json":
        dataset_path = (config_path.parent / str(dataset_cfg["path"])).resolve()
        metadata, cases = load_case_dataset(dataset_path)
        cases, selection = select_synthetic_pilot(
            cases, count=int(dataset_cfg.get("count", 24)),
            version=str(dataset_cfg.get("selection_version", "UA-002-SYNTHETIC-24-v1")),
            exclude_case_ids=dataset_cfg.get("exclude_case_ids", []),
        )
        metadata = {**metadata, "dataset_file_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                    "selection": selection}
    elif dataset_cfg.get("kind") == "hotpotqa_distractor_parquet":
        dataset_path = Path(str(dataset_cfg["path"])).expanduser()
        if not dataset_path.is_absolute():
            dataset_path = (config_path.parent / dataset_path).resolve()
        exclude_source_ids = dataset_cfg.get("exclude_source_ids", [])
        if not isinstance(exclude_source_ids, list) or any(not isinstance(value, str) for value in exclude_source_ids):
            raise ValueError("exclude_source_ids must be an array of strings")
        metadata, cases = load_hotpot_cases(dataset_path, count=int(dataset_cfg.get("count", 24)),
                                            selection_version=str(dataset_cfg.get("selection_version", "UA-002-HOTPOT-24-v1")),
                                            exclude_source_ids=exclude_source_ids)
        previous_sample_path = dataset_path.parent / "evaluator_cases.json"
        if previous_sample_path.is_file():
            earlier = json.loads(previous_sample_path.read_text(encoding="utf-8"))
            earlier_ids = {str(row["source_id"]) for row in earlier if isinstance(row, dict) and "source_id" in row}
            current_ids = {source_id for values in metadata["selection_source_ids"].values() for source_id in values}
            metadata["prior_development_overlap"] = sorted(earlier_ids & current_ids)
    else:
        raise ValueError("Unsupported evaluation dataset kind")
    return metadata, cases


def _rescore(args: argparse.Namespace) -> int:
    from .evaluation_runner import rescore_run

    config_path = args.config.expanduser().resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metadata, cases = _load_dataset_from_config(config_path, config)
        result = rescore_run(args.source_dir, metadata, cases, output_dir=args.output_dir)
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        print(f"uaai rescore: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output_dir": str(result["output_dir"]), "summary": result["summary"],
                      "model_inference_performed": False}, indent=2, sort_keys=True))
    return 0


def _uncertainty(args: argparse.Namespace) -> int:
    from .uncertainty_runner import (
        historical_hotpot_exclusions,
        load_uncertainty_hotpot_sample,
        run_uncertainty_collection,
        summarise_uncertainty_run,
    )

    if args.uncertainty_command == "summarise":
        try:
            summary = summarise_uncertainty_run(args.run_dir)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"uaai uncertainty summarise: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    config_path = args.config.expanduser().resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not isinstance(config.get("dataset"), dict):
            raise ValueError("Uncertainty config must contain a dataset object")
        dataset_cfg = config["dataset"]
        if dataset_cfg.get("kind") != "hotpotqa_distractor_parquet":
            raise ValueError("UA-003A collection currently supports the pinned HotpotQA distractor dataset")
        dataset_path = Path(str(dataset_cfg["path"])).expanduser()
        if not dataset_path.is_absolute():
            dataset_path = (config_path.parent / dataset_path).resolve()
        historical = historical_hotpot_exclusions(Path(__file__).resolve().parents[2])
        exclusions = {value for values in historical.values() for value in values}
        additional = dataset_cfg.get("additional_excluded_source_ids", [])
        if not isinstance(additional, list) or any(not isinstance(value, str) for value in additional):
            raise ValueError("additional_excluded_source_ids must be an array of strings")
        exclusions.update(additional)
        metadata, cases = load_uncertainty_hotpot_sample(
            dataset_path, count=int(dataset_cfg.get("count", 240)),
            selection_version=str(dataset_cfg.get("selection_version", "UA-003A-HOTPOT-240-v1")),
            exclude_source_ids=exclusions,
        )
        metadata["historical_exclusion_sources"] = historical
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            cases = cases[:args.limit]
            metadata["engineering_smoke_limit"] = args.limit
        output = args.output_dir or Path(config.get("output_dir", "evaluations/local_llm_runs/ua003a"))
        if not output.is_absolute():
            output = (config_path.parent / output).resolve()
        generation = config.get("generation", {})
        budgets = config.get("budgets", {})
        summary = run_uncertainty_collection(
            metadata, cases, output_dir=output, model=str(config.get("model", "qwen3:4b")),
            endpoint=str(config.get("endpoint", "http://127.0.0.1:11434/api/chat")),
            repeated_samples=int(config.get("repeated_samples", 4)),
            sampling_temperature=float(generation.get("sampling_temperature", 0.7)),
            primary_seed=int(generation.get("primary_seed", 17)),
            sample_seed_base=int(generation.get("sample_seed_base", 30_000)),
            num_ctx=int(generation.get("num_ctx", 8192)),
            num_predict=int(generation.get("num_predict", 384)),
            timeout_seconds=float(generation.get("timeout_seconds", 120)),
            keep_alive=str(generation.get("keep_alive", "30m")),
            max_tokens=int(budgets.get("max_tokens", 12_000)),
            max_seconds=float(budgets.get("max_seconds", 180)),
            prompt_variant=str(config.get("prompt_variant", "investigator-uncertainty-acquisition-v2")),
            resume=args.resume,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        print(f"uaai uncertainty collect: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
