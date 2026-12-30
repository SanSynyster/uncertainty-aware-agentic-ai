from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from packages.agent_core.controller import ExecutionTrace, TraceEvent
from packages.agent_core.evaluation_runner import (
    EvaluationCase,
    StrategyConfig,
    _lexical_fact_hit,
    _model_json_payload,
    aggregate_results,
    load_case_dataset,
    normalize_answer,
    paired_bootstrap,
    rescore_run,
    run_evaluation,
    score_case,
    select_synthetic_pilot,
    token_f1,
    validate_cases,
)
from packages.agent_core.investigator import InvestigationResult, Investigator
from packages.agent_core.orchestration import forced_follow_up_query
from packages.agent_core.providers import DeterministicProvider

DATASET = Path(__file__).parents[2] / "benchmarks/datasets/ua002_synthetic_v1.json"
CORRECTED_DATASET = Path(__file__).parents[2] / "benchmarks/datasets/ua002_synthetic_v1_2.json"


def test_authored_dataset_validates_and_frozen_selection_covers_all_categories() -> None:
    metadata, cases = load_case_dataset(DATASET)
    selected, selection = select_synthetic_pilot(cases)
    assert metadata["case_count"] == 48
    assert len(cases) == 48
    assert len(selected) == 24
    assert sum(len(group) for group in selection["category_case_ids"].values()) == 24
    assert set(selection["category_case_ids"]) == {case.category for case in selected}
    config = json.loads((Path(__file__).parents[2] / "experiments/configs/ua002_synthetic_pilot.json").read_text())
    revised, revised_selection = select_synthetic_pilot(
        cases, count=12, version=config["dataset"]["selection_version"],
        exclude_case_ids=config["dataset"]["exclude_case_ids"],
    )
    assert len(revised) == 12
    assert not ({case.case_id for case in revised} & set(config["dataset"]["exclude_case_ids"]))
    assert len(revised_selection["excluded_prior_case_ids"]) == 24


def test_corrected_dataset_has_new_identity_and_fixes_reviewed_annotations() -> None:
    import hashlib

    original_bytes = DATASET.read_bytes()
    original_meta, _ = load_case_dataset(DATASET)
    meta, cases = load_case_dataset(CORRECTED_DATASET)
    by_id = {case.case_id: case for case in cases}
    assert hashlib.sha256(original_bytes).hexdigest() == "2a6601a5fb3cba81e8f10c6b991c7d6450d403e9e878ec607992d8bf3867ede3"
    assert original_meta["version"] == "1.1.0"
    assert meta["version"] == "1.2.0"
    assert by_id["syn-09"].reference_answers is not None
    assert "case ledger" not in by_id["syn-09"].reference_answers[0]
    assert by_id["syn-09"].required_facts == ("Sela Orin", "9 May 2032")
    assert by_id["syn-14"].supporting_evidence_sets == (("record-a",),)
    assert by_id["syn-38"].required_facts == ("Oren Vale",)
    assert by_id["syn-41"].required_facts == ("Iria Moss",)
    assert "84 seats" in by_id["syn-35"].documents[0]["text"]
    assert "72 seats" in by_id["syn-35"].documents[1]["text"]
    assert by_id["syn-35"].answerable_from_complete_corpus is False
    assert all("unrelated" not in doc["text"].casefold() for case in cases for doc in case.documents)


def test_dataset_rejects_duplicate_and_unknown_support_references() -> None:
    case = EvaluationCase("a", "d", "v1", "question?", "c", ({"id": "doc", "text": "Text."},),
                          reference_answers=("answer",), answerable_from_complete_corpus=True,
                          supporting_evidence_sets=(("missing",),))
    with pytest.raises(ValueError, match="Supporting evidence reference"):
        validate_cases([case])
    with pytest.raises(ValueError, match="unique"):
        validate_cases([case, case])


def test_answer_normalisation_preserves_negation_and_numeric_distinctions() -> None:
    assert normalize_answer("The valve was NOT replaced in 2032.") == "valve was not replaced in 2032"
    assert normalize_answer("The valve was not replaced in 2032") != normalize_answer("The valve was replaced in 2032")
    assert token_f1("twenty crates", "20 crates") < 1
    assert token_f1("the red crate", "red crate") == 1


def test_answer_normalisation_preserves_numeric_sign_percent_decimal_and_units() -> None:
    assert normalize_answer("-5") != normalize_answer("5")
    assert normalize_answer("5%") == normalize_answer("5 percent")
    assert normalize_answer("5%") != normalize_answer("5")
    assert normalize_answer("-2.75 kg") == "-2.75 kg"
    assert normalize_answer("2.75 kg") != normalize_answer("2.75 lb")
    assert not _lexical_fact_hit("The pump was not tested by Team Delta.", "Team Delta")
    assert _lexical_fact_hit("Team Delta tested the pump.", "Team Delta")


def test_model_decision_parser_accepts_ollama_envelope_and_rejects_malformed_nested_content() -> None:
    envelope = json.dumps({"model": "qwen3:4b", "message": {"role": "assistant", "content":
        '{"decision":"DEFER","claims":[],"requested_evidence":[],"explanation":"not established"}'},
        "done": True})
    assert _model_json_payload(envelope) == {
        "decision": "DEFER", "claims": [], "requested_evidence": [], "explanation": "not established",
    }
    malformed = json.dumps({"model": "qwen3:4b", "message": {"role": "assistant", "content": "{bad"}})
    assert _model_json_payload(malformed) is None
    missing_content = json.dumps({"model": "qwen3:4b", "message": {"role": "assistant"}})
    assert _model_json_payload(missing_content) is None


def test_forced_query_expansion_excludes_adapter_formatting_and_source_title() -> None:
    query = forced_follow_up_query(
        "What cargo arrived?",
        ["Source: Harbor Archive. Sentence: Red lantern cargo was delivered."],
    )
    tokens = set(query.casefold().split())
    assert "source" not in tokens
    assert "sentence" not in tokens
    assert "harbor" not in tokens
    assert "archive" not in tokens
    assert "lantern" in tokens


def test_score_case_classifies_ollama_model_defer_and_rejected_follow_up() -> None:
    case = EvaluationCase("envelope", "synthetic", "v1", "Question?", "c", (),
                          reference_answers=("answer",), answerable_from_complete_corpus=True)
    model_defer = json.dumps({"model": "qwen3:4b", "message": {"role": "assistant", "content":
        '{"decision":"DEFER","claims":[],"requested_evidence":[],"explanation":"not supported"}'}})
    first = TraceEvent(iteration=1, event="tool_call", actor="iterative", query="Question?", success=True,
                       retrieval_returned_count=1, newly_acquired_evidence_count=1)
    call = TraceEvent(iteration=2, event="model_call", actor="iterative", raw_model_output=model_defer,
                      provider_invoked=True, provider_response_received=True, validation_outcome="valid")
    result = InvestigationResult(
        question=case.question, strategy="iterative", answer=None, decision="DEFER",
        reason_code="decision_defer", reason="not supported", evidence=(), claims=(),
        trace=ExecutionTrace("iterative", [first, call]), resource_usage={}, elapsed_seconds=1.0,
        prompt_identity={}, runtime_metadata={}, execution_configuration={}, generation_configuration={},
        model_reported_uncertainty=None,
    )
    row = score_case(case, result, "model_directed_iterative")
    assert row["model_selected_decision"] == "DEFER"
    assert row["explicit_model_abstention"] is True
    assert row["terminal_outcome"] == "model_abstention"

    follow_up = json.dumps({"model": "qwen3:4b", "message": {"role": "assistant", "content":
        '{"decision":"ACQUIRE_INFORMATION","requested_evidence":["same query"],"claims":[],"explanation":"check"}'}})
    rejected_call = TraceEvent(iteration=2, event="model_call", actor="iterative", raw_model_output=follow_up,
                               provider_invoked=True, provider_response_received=True, validation_outcome="valid")
    rejected_trace = ExecutionTrace("iterative", [first, rejected_call,
        TraceEvent(iteration=3, event="decision", actor="controller", decision="DEFER")])
    rejected_result = replace(result, trace=rejected_trace, reason_code="retrieval_limit_reached")
    rejected = score_case(case, rejected_result, "model_directed_iterative")
    assert rejected["model_requested_follow_up"] is True
    assert rejected["rejected_follow_up_request"] is True
    assert rejected["terminal_outcome"] == "application_deferral"


def test_paired_bootstrap_is_reproducible_and_reports_effective_n() -> None:
    left, right = [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]
    first = paired_bootstrap(left, right, seed=17, resamples=250)
    assert first == paired_bootstrap(left, right, seed=17, resamples=250)
    assert first["n"] == 3
    assert first["difference_mean"] == pytest.approx(1 / 3)
    assert paired_bootstrap([], []).get("ci95") is None


def test_scoring_distinguishes_acquired_and_model_visible_support(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([{"id": "source-a", "text": "The ferry Northwind received a blue pennant."}]))
    case = EvaluationCase("case1", "synthetic", "v1", "Which ferry received the blue pennant?", "corpus1",
                          ({"id": "source-a", "text": "The ferry Northwind received a blue pennant."},),
                          ("Northwind",), True, ("Northwind",), (("source-a",),), "direct",
                          annotated_supporting_evidence=("source-a",))
    report = {"decision": "ACT", "claims": [{"text": "Northwind", "evidence_aliases": ["E1"]}],
              "explanation": "The source names Northwind.", "requested_evidence": [],
              "escalation_reason": "", "uncertainty": {}}
    result = Investigator(corpus, provider=DeterministicProvider(report)).investigate(case.question, strategy="fixed")
    row = score_case(case, result, "fixed_small")
    assert row["exact_match"] is True
    assert row["support_recall_acquired"] == 1
    assert row["support_recall_visible"] == 1
    assert row["alternative_sufficient_support_set_complete"] is True
    assert row["semantic_assessment"] == ["not_assessed"]


def test_partial_reference_support_does_not_become_a_sufficient_support_claim(tmp_path: Path) -> None:
    corpus = tmp_path / "partial.json"
    corpus.write_text(json.dumps([{"id": "source-a", "text": "Technician Lena Orr inspected valve A-9."}]))
    case = EvaluationCase(
        "partial", "synthetic", "v1", "Who inspected valve A-9 and what pressure?", "partial",
        ({"id": "source-a", "text": "Technician Lena Orr inspected valve A-9."},),
        reference_answers=("Lena Orr; pressure not recorded",), answerable_from_complete_corpus=False,
        required_facts=("Lena Orr",), category="partially_answerable",
        annotated_supporting_evidence=("source-a",), supporting_evidence_sets=(),
    )
    report = {"decision": "ACT", "claims": [{"text": "Lena Orr inspected valve A-9.", "evidence_aliases": ["E1"]}],
              "explanation": "The record names the inspector.", "requested_evidence": [],
              "escalation_reason": "", "uncertainty": {}}
    result = Investigator(corpus, provider=DeterministicProvider(report)).investigate(case.question, strategy="fixed")
    row = score_case(case, result, "fixed_small")
    assert row["support_recall_acquired"] is None
    assert row["support_annotation_status"] == "no_applicable_positive_support"
    assert row["alternative_sufficient_support_set_complete"] is None
    assert row["semantic_assessment"] == ["not_assessed"]
    assert row["exact_match"] is None


def test_empty_positive_support_and_absent_required_facts_remain_unavailable(tmp_path: Path) -> None:
    corpus = tmp_path / "empty-labels.json"
    corpus.write_text(json.dumps([{"id": "source-a", "text": "The log mentions Team Delta."}]))
    case = EvaluationCase(
        "empty-labels", "synthetic", "v1", "Which team is named?", "empty-labels",
        ({"id": "source-a", "text": "The log mentions Team Delta."},),
        reference_answers=("Team Delta",), answerable_from_complete_corpus=True,
        required_facts=(), annotated_supporting_evidence=(),
    )
    result = Investigator(corpus, provider=DeterministicProvider({
        "decision": "ACT", "claims": [{"text": "Team Delta", "evidence_aliases": ["E1"]}],
        "explanation": "The record names Team Delta.", "requested_evidence": [],
        "escalation_reason": "", "uncertainty": {},
    })).investigate(case.question, strategy="fixed")
    row = score_case(case, result, "fixed")
    assert row["support_annotation_status"] == "empty_support_requirements"
    assert row["support_recall_acquired"] is None
    assert row["required_fact_lexical_phrase_coverage"] is None


def test_negated_required_fact_is_not_counted_by_the_lexical_diagnostic(tmp_path: Path) -> None:
    corpus = tmp_path / "negated-fact.json"
    corpus.write_text(json.dumps([{"id": "source-a", "text": "Team Delta did not inspect pump P-4."}]))
    case = EvaluationCase(
        "negated-fact", "synthetic", "v1", "Who inspected pump P-4?", "negated-fact",
        ({"id": "source-a", "text": "Team Delta did not inspect pump P-4."},),
        reference_answers=("Team Delta",), answerable_from_complete_corpus=True,
        required_facts=("Team Delta",), annotated_supporting_evidence=("source-a",),
    )
    result = Investigator(corpus, provider=DeterministicProvider({
        "decision": "ACT", "claims": [{"text": "Team Delta did not inspect pump P-4.", "evidence_aliases": ["E1"]}],
        "explanation": "The sentence contains a negation.", "requested_evidence": [],
        "escalation_reason": "", "uncertainty": {},
    })).investigate(case.question, strategy="fixed")
    row = score_case(case, result, "fixed")
    assert row["required_fact_lexical_phrase_coverage"] == 0
    assert row["required_facts_lexically_present"] is False


def test_explicit_model_abstention_is_distinct_from_application_deferral(tmp_path: Path) -> None:
    corpus = tmp_path / "abstention.json"
    corpus.write_text(json.dumps([{"id": "source-a", "text": "Record contains no answer."}]))
    case = EvaluationCase("abstain", "synthetic", "v1", "What happened in the record?", "abstain",
                          ({"id": "source-a", "text": "Record contains no answer."},),
                          reference_answers=("unknown",), answerable_from_complete_corpus=False)
    report = {"decision": "DEFER", "claims": [], "explanation": "The evidence is insufficient.",
              "requested_evidence": [], "escalation_reason": "", "uncertainty": {}}
    result = Investigator(corpus, provider=DeterministicProvider(report)).investigate(case.question, strategy="fixed")
    row = score_case(case, result, "fixed_small")
    assert row["terminal_outcome"] == "model_abstention"
    assert row["explicit_model_abstention"] is True


def test_deterministic_end_to_end_run_records_all_strategies_and_resumes(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    reference_answer = case.reference_answers[0] if case.reference_answers else "unknown"
    response = {"decision": "ACT", "claims": [{"text": reference_answer, "evidence_aliases": ["E1"]}],
                "explanation": "Factual record.", "requested_evidence": [], "escalation_reason": "", "uncertainty": {}}
    strategies = (StrategyConfig("fixed_small", "fixed", 3),
                  StrategyConfig("iterative", "iterative", 3, 2, 1),
                  StrategyConfig("forced", "iterative", 3, 2, 1, True))
    def factory(_case, _strategy):
        return DeterministicProvider(response)
    output = tmp_path / "experiment"
    first = run_evaluation(metadata, [case], output_dir=output, strategies=strategies,
                           provider_factory=factory, progress=None)
    assert first["completed_assignments"] == 3
    rows = [json.loads(line) for line in (output / "assignments.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert {row["strategy"] for row in rows} == {"fixed_small", "iterative", "forced"}
    resumed = run_evaluation(metadata, [case], output_dir=output, strategies=strategies,
                             provider_factory=factory, progress=None, resume=True)
    assert resumed["completed_assignments"] == 3
    assert len((output / "assignments.jsonl").read_text().splitlines()) == 3


def test_interrupted_run_continues_missing_assignments_without_overwriting(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    expected = case.reference_answers[0] if case.reference_answers else "unknown"
    response: dict[str, object] = {"decision": "ACT", "claims": [{"text": expected, "evidence_aliases": ["E1"]}],
                                   "explanation": "Record.", "requested_evidence": [],
                                   "escalation_reason": "", "uncertainty": {}}
    strategies = (StrategyConfig("small", "fixed", 3), StrategyConfig("large", "fixed", 5))
    calls = 0

    def interrupted_factory(_case, _strategy):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return DeterministicProvider(response)

    output = tmp_path / "partial"
    with pytest.raises(KeyboardInterrupt):
        run_evaluation(metadata, [case], output_dir=output, strategies=strategies,
                       provider_factory=interrupted_factory, progress=None)
    before = (output / "assignments.jsonl").read_text().splitlines()
    assert len(before) == 1
    resumed = run_evaluation(metadata, [case], output_dir=output, strategies=strategies,
                             provider_factory=lambda *_: DeterministicProvider(response),
                             progress=None, resume=True)
    after = (output / "assignments.jsonl").read_text().splitlines()
    assert len(after) == 2
    assert after[0] == before[0]
    assert resumed["completed_assignments"] == 2


def test_resume_rejects_incompatible_configuration(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    strategy = (StrategyConfig("fixed", "fixed", 3),)
    run_evaluation(metadata, [case], output_dir=tmp_path / "run", strategies=strategy,
                   progress=None, provider_factory=lambda *_: DeterministicProvider({"decision": "DEFER", "claims": [], "explanation": "n/a", "requested_evidence": [], "escalation_reason": "", "uncertainty": {}}))
    with pytest.raises(ValueError, match="configuration differs"):
        run_evaluation(metadata, [case], output_dir=tmp_path / "run", strategies=strategy,
                       max_tokens=100, progress=None, resume=True)


def test_evaluation_rejects_invalid_budgets_before_assigning_cases(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    with pytest.raises(ValueError, match="max_tokens"):
        run_evaluation(metadata, [case], output_dir=tmp_path / "invalid", max_tokens=-1, progress=None)
    with pytest.raises(ValueError, match="max_seconds"):
        run_evaluation(metadata, [case], output_dir=tmp_path / "invalid", max_seconds=float("nan"), progress=None)
    with pytest.raises(ValueError, match="max_seconds"):
        run_evaluation(metadata, [case], output_dir=tmp_path / "invalid", max_seconds=-0.1, progress=None)
    with pytest.raises(ValueError, match="max_operations"):
        run_evaluation(metadata, [case], output_dir=tmp_path / "invalid", max_operations=-1, progress=None)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("change", ["question", "corpus", "labels", "dataset_version"])
def test_resume_rejects_changed_case_content_and_labels(tmp_path: Path, change: str) -> None:
    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    output = tmp_path / change
    strategy = (StrategyConfig("fixed", "fixed", 3),)
    def provider_factory(*_):
        return DeterministicProvider({
            "decision": "DEFER", "claims": [], "explanation": "none",
            "requested_evidence": [], "escalation_reason": "", "uncertainty": {},
        })
    run_evaluation(metadata, [case], output_dir=output, strategies=strategy, progress=None,
                   provider_factory=provider_factory)
    if change == "question":
        changed = replace(case, question=case.question + " Please verify.")
    elif change == "corpus":
        changed = replace(
            case,
            documents=({**case.documents[0], "text": case.documents[0]["text"] + " Added."}, *case.documents[1:]),
        )
    elif change == "labels":
        changed = replace(case, reference_answers=("different answer",))
    else:
        changed = replace(case, dataset_version="newer-version")
    with pytest.raises(ValueError, match="differs"):
        run_evaluation(metadata, [changed], output_dir=output, strategies=strategy, progress=None,
                       resume=True, provider_factory=provider_factory)


def test_evaluation_accepts_maximum_follow_up_limit(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    strategy = (StrategyConfig("iterative-max", "iterative", 3, 2, 8),)
    summary = run_evaluation(
        metadata, [case], output_dir=tmp_path / "max-followups", strategies=strategy,
        provider_factory=lambda *_: DeterministicProvider({
            "decision": "DEFER", "claims": [], "explanation": "Insufficient.",
            "requested_evidence": [], "escalation_reason": "", "uncertainty": {},
        }), progress=None,
    )
    row = json.loads((tmp_path / "max-followups" / "assignments.jsonl").read_text().splitlines()[0])
    assert summary["completed_assignments"] == 1
    assert row["execution_configuration"]["max_follow_up_retrievals"] == 8


def test_aggregation_keeps_failed_assignments_in_denominator_and_status() -> None:
    summary = aggregate_results([
        {"assignment_status": "completed", "strategy": "s", "exact_match_answered": True,
         "exact_match_labeled_assignment": True, "exact_match_answer_yield": True,
         "answer_coverage": True, "complete_annotated_support_acquired": True},
        {"assignment_status": "failed", "strategy": "s", "case_id": "x"},
    ])
    assert summary["assignment_status_counts"] == {"completed": 1, "failed": 1}
    assert summary["overall"]["assigned"] == 2
    assert summary["overall"]["failed"] == 1
    assert summary["by_strategy"]["s"]["assigned"] == 2
    assert summary["by_strategy"]["s"]["exact_match_answered"]["denominator"] == 1
    assert summary["by_strategy"]["s"]["exact_match_answer_yield"]["denominator"] == 2
    assert summary["stratified"]["dataset"]["unknown"]["by_strategy"]["s"]["failed"] == 1


def test_aggregate_has_direct_model_vs_forced_pair_for_historical_strategy_name() -> None:
    rows = []
    for strategy, recall, calls in (("model_directed_iterative", 0.5, 1), ("forced_follow_up", 1.0, 2)):
        rows.append({"assignment_status": "completed", "case_id": "c1", "strategy": strategy,
                     "support_recall_initial": 0.5, "support_recall_acquired": recall,
                     "support_gain_follow_up": recall - 0.5, "exact_match_answer_yield": False,
                     "exact_match_answered": False, "answer_coverage": True,
                     "provider_invocations": calls, "retrieval_attempts": calls,
                     "known_token_subtotal": 100 * calls, "latency_seconds": float(calls)})
    pair = aggregate_results(rows)["paired_comparisons"]["model_directed_iterative_minus_forced_follow_up_v2"]
    assert pair["paired_cases"] == 1
    assert pair["forced_strategy_identity"] == "forced_follow_up"
    assert pair["final_support_recall"]["difference_mean"] == -0.5
    assert pair["model_calls"]["difference_mean"] == -1


def test_offline_rescore_preserves_source_ledger_and_records_its_identity(tmp_path: Path) -> None:
    import hashlib

    metadata, cases = load_case_dataset(DATASET)
    case = next(item for item in cases if item.category == "direct")
    metadata = {**metadata, "dataset_file_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
                "selection": {"version": "test-case-v1", "case_ids": [case.case_id]}}
    source = tmp_path / "source"
    run_evaluation(metadata, [case], output_dir=source, strategies=(StrategyConfig("fixed", "fixed", 3),),
                   progress=None, provider_factory=lambda *_: DeterministicProvider({
                       "decision": "ACT", "claims": [{"text": "The Meridian", "evidence_aliases": ["E1"]}],
                       "explanation": "fixture", "requested_evidence": [], "escalation_reason": "", "uncertainty": {},
                   }))
    ledger = source / "assignments.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    result = rescore_run(source, metadata, [case])
    after = hashlib.sha256(ledger.read_bytes()).hexdigest()
    rescored = (result["output_dir"] / "assignments.jsonl").read_text().splitlines()
    row = json.loads(rescored[0])
    manifest = json.loads((result["output_dir"] / "rescore_manifest.json").read_text())
    assert before == after == result["summary"]["source_ledger_sha256"]
    assert row["source_execution_record_sha256"]
    assert row["trace"]
    assert manifest["offline_only"] is True and manifest["model_inference_performed"] is False


def test_resume_quarantines_only_truncated_final_record_and_reruns_its_assignment(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    selected = [case for case in cases if case.category == "direct"][:2]
    output = tmp_path / "resume-tail"
    strategy = (StrategyConfig("fixed", "fixed", 3),)
    factory_calls = 0

    def provider_factory(*_):
        nonlocal factory_calls
        factory_calls += 1
        return DeterministicProvider({"decision": "DEFER", "claims": [], "explanation": "none",
                                      "requested_evidence": [], "escalation_reason": "", "uncertainty": {}})

    run_evaluation(metadata, selected, output_dir=output, strategies=strategy, progress=None,
                   provider_factory=provider_factory)
    ledger = output / "assignments.jsonl"
    records = ledger.read_bytes().splitlines(keepends=True)
    ledger.write_bytes(records[0] + records[1][:20])
    summary = run_evaluation(metadata, selected, output_dir=output, strategies=strategy, progress=None,
                             resume=True, provider_factory=provider_factory)
    assert summary["completed_assignments"] == 2
    assert summary["resume_recovery"]["truncated_tail_quarantined"] is True
    assert factory_calls == 3
    assert len(ledger.read_text().splitlines()) == 2
    assert list(output.glob("assignments.jsonl.truncated-*.corrupt"))


def test_resume_rejects_malformed_record_in_middle_of_ledger(tmp_path: Path) -> None:
    metadata, cases = load_case_dataset(DATASET)
    selected = [case for case in cases if case.category == "direct"][:2]
    output = tmp_path / "resume-middle"
    strategy = (StrategyConfig("fixed", "fixed", 3),)
    def provider_factory(*_):
        return DeterministicProvider({"decision": "DEFER", "claims": [], "explanation": "none",
                                      "requested_evidence": [], "escalation_reason": "", "uncertainty": {}})
    run_evaluation(metadata, selected, output_dir=output, strategies=strategy, progress=None,
                   provider_factory=provider_factory)
    ledger = output / "assignments.jsonl"
    records = ledger.read_bytes().splitlines(keepends=True)
    ledger.write_bytes(records[0] + b"{broken}\n" + records[1])
    with pytest.raises(ValueError, match="Malformed JSONL record"):
        run_evaluation(metadata, selected, output_dir=output, strategies=strategy, progress=None,
                       resume=True, provider_factory=provider_factory)
