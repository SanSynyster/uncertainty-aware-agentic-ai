from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from packages.agent_core.answer_generation import UA006A_DIRECT_ANSWER_PROMPT_VERSION
from packages.agent_core.contracts import EvidenceReference, ExecutionContext, ResourceBudget
from packages.agent_core.entity_conditioned import (
    canonical_passage_id,
    select_entity_conditioned_query,
)
from packages.agent_core.evaluation_runner import EvaluationCase, score_case
from packages.agent_core.investigator import Investigator
from packages.agent_core.providers import ProviderRequest, ProviderResponse
from packages.agent_core.retrieval_bm25 import BM25EvidenceTool, BM25Retriever

QUESTION = "Which building did the cartographer of the Veyra route found?"
ANSWER = "Ardent Observatory"


class FixtureAnswerProvider:
    model_id = "deterministic-ua009a-reader"

    def __init__(self, *, fail: bool = False) -> None:
        self.requests: list[ProviderRequest] = []
        self.fail = fail

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        if self.fail:
            from packages.agent_core.providers import LocalProviderError
            raise LocalProviderError("fixture reader failure", stage="request")
        messages = cast(list[dict[str, Any]], request.context["messages"])
        payload = json.loads(messages[-1]["content"])
        visible = payload["visible_evidence"]
        target = any("founded Ardent Observatory" in row["text"] for row in visible)
        answer = ANSWER if target else None
        citations = [f"E{len(visible)}"] if target else []
        response = {"answer": answer, "citations": citations}
        return ProviderResponse(self.model_id, response, "stop", tokens=12,
            metadata={"prompt_eval_count": "8", "eval_count": "4"},
            raw_output=json.dumps(response))


class AcceptedAnswerProvider:
    model_id = "deterministic-accepted-reader"

    def __init__(self, reported_tokens: int = 12) -> None:
        self.requests: list[ProviderRequest] = []
        self.reported_tokens = reported_tokens

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        response = {"answer": ANSWER, "citations": ["E1"]}
        return ProviderResponse(self.model_id, response, "stop", tokens=self.reported_tokens,
            metadata={"prompt_eval_count": str(self.reported_tokens), "eval_count": "0",
                "total_duration_ns": "1000000"}, raw_output=json.dumps(response))


def _records(*, include_target: bool = True, include_titles: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{
        "id": "p-route", "canonical_passage_id": "p-route", "source_document_id": "doc-route",
        "source_title": "Route Archive",
        "content": "The Veyra route was mapped by cartographer Nilo Venn; the site name is not in this record.",
        "text": "The Veyra route was mapped by cartographer Nilo Venn; the site name is not in this record.",
    }]
    for index in range(7):
        rows.append({"id": f"p-route-note-{index}", "canonical_passage_id": f"p-route-note-{index}",
            "source_document_id": f"doc-route-note-{index}",
            "source_title": f"Route Note {index}" if include_titles else None,
            "content": f"The Veyra route cartographer record {index} discusses mapping and route planning.",
            "text": f"The Veyra route cartographer record {index} discusses mapping and route planning."})
    if include_target:
        rows.append({"id": "p-nilo", "canonical_passage_id": "p-nilo", "source_document_id": "doc-nilo",
            "source_title": "Nilo Venn" if include_titles else None,
            "content": "Nilo Venn founded Ardent Observatory in 2042.",
            "text": "Nilo Venn founded Ardent Observatory in 2042."})
    return rows


def _write_corpus(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


def _request_text(request: ProviderRequest) -> str:
    messages = cast(list[dict[str, Any]], request.context["messages"])
    return str(messages[-1]["content"])


def test_integrated_execution_retrieval_reader_and_real_evaluation_score(tmp_path: Path) -> None:
    rows = _records()
    corpus_path = _write_corpus(tmp_path / "entity-corpus.json", rows)
    provider = FixtureAnswerProvider()
    investigator = Investigator(corpus_path, provider=provider)

    result = investigator.investigate(QUESTION, strategy="entity_conditioned")

    assert result.strategy == "entity_conditioned"
    assert result.decision == "ACT"
    assert result.answer == ANSWER
    assert len(result.evidence) == 9
    initial_ids = {item["canonical_passage_id"] for item in result.evidence if item["acquired_in_round"] == 1}
    follow_up_ids = {item["canonical_passage_id"] for item in result.evidence if item["acquired_in_round"] == 2}
    assert "p-route" in initial_ids
    assert "p-nilo" not in initial_ids and follow_up_ids == {"p-nilo"}
    assert len({item["canonical_passage_id"] for item in result.evidence}) == len(result.evidence)
    assert all(item["evidence_id"] != item["canonical_passage_id"] for item in result.evidence)
    assert all(item["runtime_evidence_id"] == item["evidence_id"] for item in result.evidence)
    tool_events = [event for event in result.trace.events if event.event == "tool_call"]
    assert tool_events[0].evidence_ids == tuple(f"E{index}" for index in range(1, 9))
    assert set(tool_events[0].canonical_evidence_ids) == initial_ids
    runtime_follow_up = next(item["runtime_evidence_id"] for item in result.evidence
        if item["canonical_passage_id"] in follow_up_ids)
    assert dict(tool_events[1].retrieval_alias_map) == {"E1": runtime_follow_up}
    assert tool_events[1].canonical_evidence_ids == tuple(follow_up_ids)
    assert result.resource_usage["retrieval_latency_seconds"] >= 0
    assert result.adaptive_details is not None
    selection = result.adaptive_details["selection"]
    assert selection["selected_entity"] == "Nilo Venn"
    assert selection["entity_origin"] == "evidence_text"
    assert selection["source_title_identity"] == "doc-nilo"
    assert selection["fallback_status"] is False
    assert "Nilo Venn" in selection["follow_up_query"]
    assert result.claims[0].citations_visible is True
    assert result.claims[0].semantic_support.value == "not_assessed"
    assert len(provider.requests) == 1
    assert "founded Ardent Observatory" in _request_text(provider.requests[0])
    assert result.resource_usage["entity_discovery_model_calls"] == 0
    assert all(item["reader_visible_in_calls"] == item["model_visible_in_calls"] for item in result.evidence)
    from packages.agent_core.cli import render_human
    readable = render_human(result)
    encoded = json.dumps(result.to_dict(), ensure_ascii=False)
    assert "Strategy: entity_conditioned" in readable
    assert "Nilo Venn" in readable and "p-nilo" in readable
    assert '"canonical_passage_id": "p-nilo"' in encoded
    assert '"follow_up_query"' in encoded

    support_ids = tuple(sorted({"p-route", "p-nilo"}))
    case = EvaluationCase("entity-case", "fictional", "v1", QUESTION, "fictional-corpus",
        tuple({"id": row["id"], "text": row["text"]} for row in rows),
        reference_answers=(ANSWER,), answerable_from_complete_corpus=True,
        annotated_supporting_evidence=support_ids, category="bridge")
    scored = score_case(case, result, "entity_conditioned")
    assert scored["exact_match"] is True
    assert scored["support_recall_initial"] == 0.5
    assert scored["support_recall_acquired"] == 1.0
    assert scored["complete_annotated_support_acquired"] is True


def test_no_eligible_entity_uses_ordinary_continuation_query(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "untitled-corpus.json", _records(include_target=False, include_titles=False))
    provider = FixtureAnswerProvider()
    result = Investigator(path, provider=provider).investigate(QUESTION, strategy="entity_conditioned")
    assert result.decision == "DEFER"
    assert result.adaptive_details is not None
    selection = result.adaptive_details["selection"]
    assert selection["selected_entity"] is None
    assert selection["fallback_status"] is True
    assert selection["follow_up_query"] == QUESTION
    assert [event.purpose for event in result.trace.events if event.event == "tool_call"] == [
        "initial BM25 retrieval", "ordinary continuation fallback"]
    assert result.resource_usage["retrieval_calls"] == 2
    assert result.resource_usage["additional_evidence_count"] == 0
    assert result.adaptive_details["selection"]["execution_fallback_reason"] == (
        "follow_up_returned_no_new_unique_passages_initial_evidence_preserved")
    assert len(provider.requests) == 1
    scored = score_case(EvaluationCase("no-entity-score", "fictional", "v1", QUESTION, "pool",
        tuple({"id": row["id"], "text": row["text"]} for row in _records(include_target=False,
            include_titles=False)), reference_answers=(ANSWER,), answerable_from_complete_corpus=True,
        annotated_supporting_evidence=("p-route", "p-not-available")), result, "entity_conditioned")
    assert scored["support_recall_initial"] == 0.5
    assert scored["support_recall_acquired"] == 0.5
    assert scored["newly_complete_annotated_support"] is False


def test_follow_up_and_reader_budget_keeps_initial_evidence(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "budget-corpus.json", _records())
    provider = FixtureAnswerProvider()
    result = Investigator(path, provider=provider).investigate(QUESTION, strategy="entity_conditioned",
        budget=ResourceBudget(max_iterations=4, max_tool_calls=2, max_tokens=12_000, max_seconds=180,
            max_retries=0, max_cost=0))
    assert len(result.evidence) == 8
    assert result.resource_usage["retrieval_calls"] == 1
    assert result.decision == "DEFER"
    assert result.reason_code == "candidate_unavailable"
    assert result.adaptive_details is not None
    assert "shared_operation_budget" in result.adaptive_details["selection"]["execution_fallback_reason"]


def test_iteration_budget_still_emits_terminal_result_trace(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "iteration-budget.json", _records())
    provider = FixtureAnswerProvider()
    result = Investigator(path, provider=provider).investigate(QUESTION, strategy="entity_conditioned",
        budget=ResourceBudget(max_iterations=1, max_tool_calls=3, max_tokens=12_000, max_seconds=180,
            max_retries=0, max_cost=0))
    assert len(result.evidence) == 8
    assert result.adaptive_details is not None
    assert result.adaptive_details["selection"]["execution_fallback_reason"] == (
        "iteration_budget_cannot_cover_follow_up")
    assert len(provider.requests) == 1
    assert result.trace.events[-1].event in {"decision", "terminal_override", "phase_budget_exhausted"}
    assert result.trace.events[-1].decision == "DEFER"


def test_follow_up_failure_preserves_initial_evidence_and_still_reads_it(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from packages.agent_core.ua009a import UniqueBM25EvidenceTool

    original = UniqueBM25EvidenceTool.invoke
    call_count = 0

    def fail_second(self: Any, arguments: dict[str, object], context: Any):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            from packages.agent_core.contracts import ToolFailure, ToolResult
            return ToolResult(self.contract.name, {"query": arguments["query"]},
                failure=ToolFailure("fixture_failure", "follow-up unavailable"))
        return original(self, arguments, context)

    monkeypatch.setattr(UniqueBM25EvidenceTool, "invoke", fail_second)
    path = _write_corpus(tmp_path / "failure-corpus.json", _records())
    provider = FixtureAnswerProvider()
    result = Investigator(path, provider=provider).investigate(QUESTION, strategy="entity_conditioned")
    assert result.evidence
    assert len(result.evidence) == 8
    assert result.resource_usage["failed_provider_invocations"] == 0
    assert result.adaptive_details is not None
    assert result.adaptive_details["follow_up_retrieval_failure"] == "fixture_failure"
    assert result.adaptive_details["follow_up_retrieval_failure"] == "fixture_failure"
    assert len(provider.requests) == 1


def test_reader_failure_preserves_retrieved_evidence(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "reader-failure.json", _records())
    result = Investigator(path, provider=FixtureAnswerProvider(fail=True)).investigate(
        QUESTION, strategy="entity_conditioned")
    assert result.decision == "DEFER"
    assert result.evidence
    assert result.resource_usage["failed_provider_invocations"] == 1
    assert result.resource_usage["reader_visible_evidence_count"] == len(result.evidence)
    assert all(item["model_visible_in_calls"] == [1] for item in result.evidence)
    assert all(item["reader_visible_in_calls"] == [1] for item in result.evidence)
    assert result.to_dict()["trace"][-2]["event"] == "answer_generation"


def test_title_collision_prefers_exact_identity_and_rejects_ambiguous_fallback() -> None:
    ref = EvidenceReference("fixture", "p-current", "text", "v1", 0)
    evidence = [{"evidence_id": "fixture:p-current:text:snapshot:0", "passage_id": "p-current",
        "content": "The intermediate lead is Popular Science.", "source_title": "Current Report",
        "retrieval_rank": 1}]
    reference_map = {"fixture:p-current:text:snapshot:0": ref}
    catalogue: list[dict[str, Any]] = [
        {"id": "p-current", "canonical_passage_id": "p-current", "source_document_id": "doc-current",
            "source_title": "Current Report", "text": evidence[0]["content"]},
        {"id": "p-upper", "canonical_passage_id": "p-upper", "source_document_id": "doc-upper",
            "source_title": "Popular Science", "text": "Uppercase document."},
        {"id": "p-lower", "canonical_passage_id": "p-lower", "source_document_id": "doc-lower",
            "source_title": "Popular science", "text": "Lowercase document."},
    ]
    selected = select_entity_conditioned_query("Which document follows the record?", evidence,
        catalogue, reference_map)
    assert selected.selected_entity == "Popular Science"
    assert selected.source_title_identity == "doc-upper"
    assert selected.entity_origin == "evidence_text"

    evidence[0]["content"] = "The intermediate lead is POPULAR SCIENCE."
    ambiguous = select_entity_conditioned_query("Which document follows the record?", evidence,
        catalogue, reference_map)
    assert ambiguous.selected_entity is None
    assert ambiguous.fallback_status is True
    assert "popular science" in ambiguous.ambiguous_normalized_title_keys


def test_explicit_canonical_identity_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not match evidence reference"):
        canonical_passage_id(EvidenceReference("fixture", "record-1", "text", "v1", 0),
            {"canonical_passage_id": "passage-other"})


def test_direct_reader_contract_and_existing_strategy_defaults_are_unchanged() -> None:
    assert UA006A_DIRECT_ANSWER_PROMPT_VERSION == "ua006a-direct-answer-v1"
    from packages.agent_core.investigator import InvestigationStrategy
    assert InvestigationStrategy.ITERATIVE.value == "iterative"
    assert InvestigationStrategy.FIXED.value == "fixed"


def test_public_fixed_strategies_use_shared_direct_reader_and_explicit_follow_up(tmp_path: Path) -> None:
    from packages.agent_core import InvestigationStrategy as PublicStrategy
    from packages.agent_core import Investigator as PublicInvestigator

    path = _write_corpus(tmp_path / "public-fixed-strategies.json", _records())
    initial_provider = FixtureAnswerProvider()
    initial = PublicInvestigator(path, provider=initial_provider).investigate(
        QUESTION, strategy=PublicStrategy.INITIAL_ONLY)
    assert initial.strategy == "initial_only"
    assert len(initial.evidence) == 8
    assert all(item["acquired_in_round"] == 1 for item in initial.evidence)
    assert len(initial_provider.requests) == 1
    assert initial.prompt_identity["version"] == UA006A_DIRECT_ANSWER_PROMPT_VERSION
    assert initial.adaptive_details is not None
    assert initial.adaptive_details["selection"]["fallback_reason"] == "initial_only_policy_selected"

    ordinary_provider = FixtureAnswerProvider()
    ordinary = PublicInvestigator(path, provider=ordinary_provider).investigate(
        QUESTION, strategy="ordinary_continuation", initial_passages=1, additional_passages=1)
    assert ordinary.strategy == "ordinary_continuation"
    assert len(ordinary.evidence) == 2
    assert ordinary.execution_configuration["retrieval_policy"] == "ordinary"
    policy_event = next(event for event in ordinary.trace.events if event.event == "retrieval_policy")
    assert policy_event.query == QUESTION
    assert policy_event.investigation_summary["fallback_reason"] == "ordinary_policy_selected"
    assert len(ordinary_provider.requests) == 1

    entity = PublicInvestigator(path, provider=FixtureAnswerProvider()).investigate(
        QUESTION, strategy="entity_conditioned", initial_passages=1, additional_passages=0)
    assert entity.execution_configuration["initial_retrieval_size"] == 1
    assert entity.execution_configuration["follow_up_passage_budget"] == 0

    with pytest.raises(ValueError, match="Unknown investigation strategy"):
        PublicInvestigator(path, provider=FixtureAnswerProvider()).investigate(QUESTION, strategy="unknown")


def test_public_strategy_acceptance_reasons_and_final_trace_describe_actual_action(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "strategy-labels.json", _records())
    cases: tuple[tuple[str, dict[str, Any], str, str], ...] = (
        ("initial_only", {"initial_passages": 8}, "initial_only_answer_accepted",
            "finish initial-only investigation"),
        ("ordinary_continuation", {"initial_passages": 8, "additional_passages": 0},
            "ordinary_continuation_answer_accepted", "finish ordinary continuation investigation"),
        ("entity_conditioned", {"entity_initial_retrieval_size": 8, "entity_follow_up_passages": 0},
            "entity_conditioned_selection_only_answer_accepted",
            "finish after entity selection without a follow-up call"),
    )
    for strategy, options, expected_code, expected_purpose in cases:
        result = Investigator(path, provider=AcceptedAnswerProvider()).investigate(
            QUESTION, strategy=strategy, **options)
        assert result.decision == "ACT"
        assert result.reason_code == expected_code
        assert result.trace.events[-1].purpose == expected_purpose
    fallback_path = _write_corpus(tmp_path / "strategy-fallback.json",
        _records(include_titles=False))
    fallback = Investigator(fallback_path, provider=AcceptedAnswerProvider()).investigate(
        QUESTION, strategy="entity_conditioned", entity_initial_retrieval_size=1,
        entity_follow_up_passages=1)
    assert fallback.decision == "ACT"
    assert fallback.reason_code == "entity_conditioned_fallback_answer_accepted"
    assert fallback.trace.events[-1].purpose == "finish after ordinary continuation fallback"


def test_direct_reader_token_operation_and_time_budgets_are_separate(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from packages.agent_core.contracts import BudgetLedger

    path = _write_corpus(tmp_path / "direct-budget.json", _records(include_target=False))

    token_provider = AcceptedAnswerProvider()
    token_result = Investigator(path, provider=token_provider).investigate(QUESTION,
        strategy="initial_only", budget=ResourceBudget(max_iterations=4, max_tool_calls=4,
            max_tokens=0, max_seconds=180, max_retries=0, max_cost=0))
    assert token_provider.requests == []
    assert token_result.reason_code == "reader_token_budget_exhausted"
    assert token_result.resource_usage["provider_invocations"] == 0
    assert token_result.resource_usage["provider_reported_total_tokens"] is None

    operation_provider = AcceptedAnswerProvider()
    operation_result = Investigator(path, provider=operation_provider).investigate(QUESTION,
        strategy="initial_only", budget=ResourceBudget(max_iterations=4, max_tool_calls=1,
            max_tokens=12_000, max_seconds=180, max_retries=0, max_cost=0))
    assert operation_provider.requests == []
    assert operation_result.reason_code == "reader_operation_budget_exhausted"

    original_elapsed = BudgetLedger.elapsed_seconds

    def expired_after_initial(self: BudgetLedger) -> float:
        return 2.0 if self.tool_calls else 0.0

    monkeypatch.setattr(BudgetLedger, "elapsed_seconds", expired_after_initial)
    time_provider = AcceptedAnswerProvider()
    time_result = Investigator(path, provider=time_provider).investigate(QUESTION,
        strategy="initial_only", budget=ResourceBudget(max_iterations=4, max_tool_calls=4,
            max_tokens=12_000, max_seconds=1, max_retries=0, max_cost=0))
    assert time_provider.requests == []
    assert time_result.reason_code == "reader_time_budget_exhausted"
    monkeypatch.setattr(BudgetLedger, "elapsed_seconds", original_elapsed)


def test_direct_reader_post_call_usage_is_recorded_when_provider_exceeds_budget(tmp_path: Path) -> None:
    provider = AcceptedAnswerProvider(reported_tokens=20_000)
    result = Investigator(_write_corpus(tmp_path / "postcall-budget.json", _records(include_target=False)),
        provider=provider).investigate(QUESTION, strategy="initial_only", max_output_tokens=64,
        budget=ResourceBudget(max_iterations=4, max_tool_calls=4, max_tokens=10_000,
            max_seconds=180, max_retries=0, max_cost=0))
    assert len(provider.requests) == 1
    assert result.reason_code == "reported_usage_exceeded_budget"
    assert result.resource_usage["provider_invocations"] == 1
    assert result.resource_usage["provider_reported_total_tokens"] == 20_000
    assert result.resource_usage["reader_budget_check"] == "provider_usage_exceeded_budget_after_call"
    assert provider.requests[0].timeout_seconds is not None
    assert 0 < provider.requests[0].timeout_seconds <= 180


def test_public_initial_only_rejects_follow_up_and_uninvoked_reader_latency_is_unknown(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "public-initial-only.json", _records())
    investigator = Investigator(path, provider=FixtureAnswerProvider())
    with pytest.raises(ValueError, match="initial_only does not allow additional passages"):
        investigator.investigate(QUESTION, strategy="initial_only", additional_passages=1)
    result = investigator.investigate(QUESTION, strategy="initial_only",
        budget=ResourceBudget(max_tool_calls=0, max_tokens=0, max_seconds=0))
    assert result.resource_usage["provider_invocations"] == 0
    assert result.resource_usage["provider_latency_seconds"] is None


def test_public_investigator_rejects_invalid_context_limits(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "invalid-context-limit.json", _records())
    with pytest.raises(ValueError, match="max_context_records"):
        Investigator(path, provider=FixtureAnswerProvider(), max_context_records=-1)
    with pytest.raises(ValueError, match="max_context_bytes"):
        Investigator(path, provider=FixtureAnswerProvider(), max_context_bytes=0)


def test_consolidated_public_example_corpus_is_loadable_and_preserves_fictional_sources() -> None:
    from packages.agent_core import load_corpus

    rows, _ = load_corpus("examples/public_investigation_corpus.json")
    ids = [row["id"] for row in rows]
    assert len(rows) == 22
    assert len(set(ids)) == len(ids)
    assert any("Nilo Venn founded Ardent Observatory" in row["text"] for row in rows)
    assert any("valve V-7 was replaced" in row["text"] for row in rows)


def test_core_requirement_diagnostic_imports_without_research_model_dependencies() -> None:
    script = """\
import builtins
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'numpy' or name.startswith('sklearn'):
        raise ImportError('blocked optional research dependency')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from packages.agent_core.structured_requirements import canonicalize_simple_decomposition
assert canonicalize_simple_decomposition({'requirements': [
    {'requirement_id': 'model-id', 'information_need': 'the route founder'}
]}).status == 'valid'
from packages.agent_core.structured_requirements import _load_optional_modeling_stack
try:
    _load_optional_modeling_stack()
except RuntimeError as exc:
    assert 'uv sync --locked --group baseline' in str(exc)
else:
    raise AssertionError('missing optional modeling dependencies were not reported')
"""
    completed = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def test_cli_exposes_opt_in_strategy_and_bounded_retrieval_options() -> None:
    from packages.agent_core.cli import _parser

    parsed = _parser().parse_args(["investigate", "question", "--strategy", "entity_conditioned",
        "--entity-initial-retrieval-size", "8", "--entity-follow-up-passages", "3",
        "--entity-retrieval-policy", "ordinary"])
    assert parsed.strategy == "entity_conditioned"
    assert parsed.entity_initial_retrieval_size == 8
    assert parsed.entity_follow_up_passages == 3
    assert parsed.entity_retrieval_policy == "ordinary"
    direct = _parser().parse_args(["investigate", "question", "--strategy", "ordinary_continuation",
        "--initial-passages", "8", "--additional-passages", "3", "--max-output-tokens", "384"])
    assert direct.strategy == "ordinary_continuation"
    assert direct.initial_passages == 8
    assert direct.additional_passages == 3
    assert direct.max_output_tokens == 384


def test_cli_rejects_unsupported_shared_and_adaptive_context_options(capsys: pytest.CaptureFixture[str]) -> None:
    from packages.agent_core.cli import main

    assert main(["investigate", "question", "--strategy", "fixed", "--initial-passages", "-5"]) == 2
    assert "direct-reader passage options are unsupported by fixed" in capsys.readouterr().err
    assert main(["investigate", "question", "--strategy", "adaptive_requirement_guided",
        "--max-context-bytes", "100"]) == 2
    assert "shared direct-reader passage/context options are unsupported" in capsys.readouterr().err


def test_integrated_bm25_ignores_irrelevant_metadata_and_duplicate_content_fields(tmp_path: Path) -> None:
    first = _records()
    second = [dict(row, content=f"changed metadata only {index}", sha256=f"hash-{index}",
        source_question_ids=[f"question-{index}"], corpus_row_number=index,
        extra_content=f"different duplicate content {index}")
        for index, row in enumerate(first)]
    left = Investigator(_write_corpus(tmp_path / "index-left.json", first), provider=FixtureAnswerProvider())
    right = Investigator(_write_corpus(tmp_path / "index-right.json", second), provider=FixtureAnswerProvider())
    left_index, right_index = left.integrated_retriever(), right.integrated_retriever()
    query = "Veyra route cartographer"
    assert [(item.reference.record_key, item.score) for item in left_index.search(query, top_k=10).results] == [
        (item.reference.record_key, item.score) for item in right_index.search(query, top_k=10).results]
    assert set(left_index._documents[0][2]) == {"text", "source_title"}


def test_ordinary_and_entity_policies_share_index_and_identical_initial_evidence(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "matched-policies.json", _records())
    investigator = Investigator(path, provider=FixtureAnswerProvider())
    cached = investigator.integrated_retriever()
    ordinary = investigator.investigate(QUESTION, strategy="entity_conditioned", entity_retrieval_policy="ordinary")
    entity = investigator.investigate(QUESTION, strategy="entity_conditioned", entity_retrieval_policy="entity_conditioned")
    assert investigator.integrated_retriever() is cached
    assert ordinary.strategy == "ordinary_continuation"
    assert ordinary.execution_configuration["retrieval_policy"] == "ordinary"
    assert ordinary.adaptive_details is not None
    assert ordinary.adaptive_details["selection"]["fallback_reason"] == "ordinary_policy_selected"
    assert ordinary.adaptive_details["selection"]["selected_entity"] is None
    initial_ordinary = [item["canonical_passage_id"] for item in ordinary.evidence if item["acquired_in_round"] == 1]
    initial_entity = [item["canonical_passage_id"] for item in entity.evidence if item["acquired_in_round"] == 1]
    assert initial_ordinary == initial_entity


def test_integrated_index_cache_invalidates_for_identity_or_configuration_change(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path / "cache-corpus.json", _records())
    investigator = Investigator(path, provider=FixtureAnswerProvider())
    first = investigator.integrated_retriever()
    assert investigator.integrated_retriever() is first
    assert investigator.integrated_retriever(indexing_config="ua009a-text-source-title-test-v2") is not first
    investigator.records[0]["source_title"] = "Changed title"
    assert investigator.integrated_retriever() is not first


def test_rank_then_exclude_matches_original_full_index_order() -> None:
    pairs = [("a", "needle alpha alpha alpha alpha"), ("b", "needle alpha"),
        ("c", "needle beta beta beta"), ("d", "needle beta")]
    references = tuple(EvidenceReference("fixture", identity, "text", "v1", 0) for identity, _ in pairs)
    retriever = BM25Retriever(references, tuple({"text": text} for _, text in pairs),
        dataset_version="v1", snapshot=0)
    full = retriever.search("needle alpha beta", top_k=4).results
    prefiltered = retriever.search("needle alpha beta", top_k=4,
        reference_filter=lambda ref: ref.record_key != "a").results
    rank_then_exclude = retriever.search("needle alpha beta", top_k=2,
        post_rank_filter=lambda item: item.reference.record_key != "a").results
    assert [item.reference.record_key for item in full] == ["a", "c", "b", "d"]
    assert [item.reference.record_key for item in prefiltered] == ["b", "c", "d"]
    assert [item.reference.record_key for item in rank_then_exclude] == ["c", "b"]
    tool_result = BM25EvidenceTool(retriever, case_id="fixture", max_top_k=4).invoke(
        {"query": "needle alpha beta", "case_id": "fixture", "top_k": 1,
         "exclude_canonical_ids": ("a",)},
        ExecutionContext("fixture", "v1", 0, (0,)))
    assert tool_result.failure is None
    assert tuple(ref.record_key for ref in tool_result.payload["retrieved_references"]) == ("c",)


def test_failed_followup_result_scores_without_crashing_and_preserves_initial_support(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from packages.agent_core.ua009a import UniqueBM25EvidenceTool

    original = UniqueBM25EvidenceTool.invoke
    call_count = 0

    def fail_second(self: Any, arguments: dict[str, object], context: Any):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            from packages.agent_core.contracts import ToolFailure, ToolResult
            return ToolResult(self.contract.name, {"query": arguments["query"]},
                failure=ToolFailure("fixture_failure", "follow-up unavailable"))
        return original(self, arguments, context)

    monkeypatch.setattr(UniqueBM25EvidenceTool, "invoke", fail_second)
    rows = _records()
    provider = FixtureAnswerProvider()
    result = Investigator(_write_corpus(tmp_path / "failed-score.json", rows), provider=provider).investigate(
        QUESTION, strategy="entity_conditioned")
    case = EvaluationCase("failed-case", "fictional", "v1", QUESTION, "pool",
        tuple({"id": row["id"], "text": row["text"]} for row in rows),
        reference_answers=(ANSWER,), answerable_from_complete_corpus=True,
        annotated_supporting_evidence=("p-route", "p-nilo"), category="bridge")
    scored = score_case(case, result, "entity_conditioned")
    assert result.resource_usage["additional_evidence_count"] == 0
    assert scored["failed_follow_up_retrievals"] == 1
    assert scored["follow_up_new_evidence_count"] == 0
    assert scored["support_recall_initial"] == scored["support_recall_acquired"] == 0.5
    assert scored["exact_match_labeled_assignment"] is False
    assert len(result.evidence) == 8


def test_context_omissions_and_reader_visibility_are_separate(tmp_path: Path) -> None:
    rows = _records(include_target=False)
    provider = FixtureAnswerProvider()
    investigator = Investigator(_write_corpus(tmp_path / "context-limits.json", rows),
        provider=provider, max_context_records=5)
    result = investigator.investigate(QUESTION, strategy="entity_conditioned", entity_follow_up_passages=0)
    retained_ids = {item["canonical_passage_id"] for item in result.evidence
        if item["retained_in_final_context"]}
    omitted_ids = {item["canonical_passage_id"] for item in result.evidence
        if not item["retained_in_final_context"]}
    scored = score_case(EvaluationCase("context-case", "fictional", "v1", QUESTION, "pool",
        tuple({"id": row["id"], "text": row["text"]} for row in rows),
        reference_answers=(ANSWER,), annotated_supporting_evidence=(next(iter(retained_ids)),
            next(iter(omitted_ids)))), result,
        "entity_conditioned")
    assert len(result.evidence) == 8
    assert result.resource_usage["context_retained_evidence_count"] == 5
    assert result.resource_usage["reader_visible_evidence_count"] == 5
    assert result.resource_usage["context_excluded_evidence_count"] == 3
    assert scored["support_recall_acquired"] == 1.0
    assert scored["support_recall_visible"] == 0.5
    assert result.trace.events[0].context_excluded_count == 3
    assert scored["input_token_subtotal"] == result.resource_usage["tokens"] - 4


def test_follow_up_acquired_but_excluded_from_final_context_has_distinct_reason(tmp_path: Path) -> None:
    provider = FixtureAnswerProvider()
    result = Investigator(_write_corpus(tmp_path / "follow-up-context-limit.json", _records()),
        provider=provider, max_context_records=8).investigate(QUESTION, strategy="entity_conditioned")
    assert result.resource_usage["additional_evidence_count"] >= 1
    assert result.resource_usage["reader_visible_evidence_count"] == 8
    assert all(item["reader_visible_in_calls"] == [1] for item in result.evidence
        if item["retained_in_final_context"])
    assert any(item["acquired_in_round"] > 1 and not item["retained_in_final_context"]
        for item in result.evidence)
    assert result.adaptive_details is not None
    assert result.adaptive_details["selection"]["execution_fallback_reason"] == (
        "follow_up_passages_acquired_but_excluded_from_reader_context")


def test_reader_budget_prevention_reports_zero_visible_passages(tmp_path: Path) -> None:
    rows = _records(include_target=False)
    provider = FixtureAnswerProvider()
    result = Investigator(_write_corpus(tmp_path / "no-reader.json", rows), provider=provider).investigate(
        QUESTION, strategy="entity_conditioned", entity_follow_up_passages=0,
        budget=ResourceBudget(max_iterations=4, max_tool_calls=1, max_tokens=12_000,
            max_seconds=180, max_retries=0, max_cost=0))
    assert provider.requests == []
    assert result.resource_usage["reader_visible_evidence_count"] == 0
    assert result.resource_usage["context_retained_evidence_count"] == 8
    assert all(item["model_visible_in_calls"] == [] for item in result.evidence)
    assert len([event for event in result.trace.events if event.event == "tool_call"]) == 1


def test_byte_limit_omission_is_recorded_and_not_counted_as_reader_visible(tmp_path: Path) -> None:
    rows = _records(include_target=False)
    provider = FixtureAnswerProvider()
    result = Investigator(_write_corpus(tmp_path / "byte-limits.json", rows),
        provider=provider, max_context_bytes=250).investigate(
            QUESTION, strategy="entity_conditioned", entity_follow_up_passages=0)
    reader_events = [event for event in result.trace.events if event.event == "answer_generation"]
    assert result.resource_usage["evidence_count"] == 8
    assert result.resource_usage["context_retained_evidence_count"] == 0
    assert result.resource_usage["reader_visible_evidence_count"] == 0
    assert result.resource_usage["context_excluded_evidence_count"] == 8
    assert reader_events == []
    assert result.trace.events[0].context_excluded_count == 8
    assert provider.requests == []


def test_unrelated_title_collision_does_not_change_no_entity_fallback() -> None:
    rows = [{"id": "p-current", "canonical_passage_id": "p-current", "source_document_id": "doc-current",
        "source_title": "Current Report", "content": "The route file has no intermediate entity.",
        "text": "The route file has no intermediate entity."},
        {"id": "p-upper", "canonical_passage_id": "p-upper", "source_document_id": "doc-upper",
         "source_title": "Popular Science", "content": "upper", "text": "upper"},
        {"id": "p-lower", "canonical_passage_id": "p-lower", "source_document_id": "doc-lower",
         "source_title": "Popular science", "content": "lower", "text": "lower"}]
    reference = EvidenceReference("fixture", "p-current", "text", "v1", 0)
    evidence = [{"evidence_id": "fixture:p-current:text:snapshot:0", "passage_id": "p-current",
        "content": rows[0]["content"], "source_title": "Current Report", "retrieval_rank": 1}]
    result = select_entity_conditioned_query("Find the route record", evidence, rows,
        {"fixture:p-current:text:snapshot:0": reference})
    assert result.fallback_reason == "mentioned_title_already_acquired"
    assert result.ambiguous_normalized_title_keys == ()


def test_query_too_long_after_entity_append_falls_back_explicitly(tmp_path: Path) -> None:
    title = "Intermediate " + "Longtitle " * 15
    question = "Which record discusses the Veyra route? " + "detail " * 45
    rows = [{"id": "p-route", "canonical_passage_id": "p-route", "source_document_id": "doc-route",
        "source_title": "Route Archive", "content": f"The route lead is {title}.",
        "text": f"The route lead is {title}."},
        {"id": "p-target", "canonical_passage_id": "p-target", "source_document_id": "doc-target",
         "source_title": title, "content": "Target record has a useful fact.", "text": "Target record has a useful fact."}]
    provider = FixtureAnswerProvider()
    investigator = Investigator(_write_corpus(tmp_path / "long-query.json", rows), provider=provider)
    result = investigator.investigate(question, strategy="entity_conditioned", entity_initial_retrieval_size=1)
    assert result.adaptive_details is not None
    selection = result.adaptive_details["selection"]
    assert selection["selected_entity"] is not None
    assert selection["execution_fallback_reason"] == "entity_follow_up_query_over_512_characters_question_fallback"
    assert len([event for event in result.trace.events if event.event == "tool_call"]) == 2
    assert [event.query for event in result.trace.events if event.event == "tool_call"][1] == question.strip()


def test_retrieval_query_limit_accepts_512_and_rejects_513_characters() -> None:
    ref = EvidenceReference("fixture", "p-query", "text", "v1", 0)
    retriever = BM25Retriever((ref,), ({"text": "query content"},), dataset_version="v1", snapshot=0)
    tool = BM25EvidenceTool(retriever, case_id="fixture")
    context = ExecutionContext("fixture", "v1", 0, (0,))
    accepted = tool.invoke({"query": "q " + "x" * 510, "case_id": "fixture", "top_k": 1}, context)
    rejected = tool.invoke({"query": "q " + "x" * 511, "case_id": "fixture", "top_k": 1}, context)
    assert accepted.failure is None
    assert rejected.failure is not None and rejected.failure.code == "invalid_query"


def test_pooled_support_mapping_prefers_exact_title_and_returns_canonical_ids() -> None:
    from packages.agent_core.entity_retrieval import PooledCorpus
    from packages.agent_core.ua009b_support import map_annotated_support_to_canonical_pool

    corpus = PooledCorpus(records=(
        {"id": "p_exact", "source_document_id": "doc-exact", "source_title": "Popular Science",
         "content": "The observatory opened in 2042.", "text": "Popular Science: The observatory opened in 2042."},
        {"id": "p_collision", "source_document_id": "doc-collision", "source_title": "Popular science",
         "content": "The observatory opened in 2042.", "text": "Popular science: The observatory opened in 2042."},
    ), title_catalogue=(), historical_identity_map={}, passage_by_title_content={}, corpus_sha256="fixture",
        stats={})
    row = {"context": {"title": ["Popular Science"], "sentences": [["The observatory opened in 2042."]]},
        "supporting_facts": {"title": ["Popular Science"], "sent_id": [0]}}
    mapped, unmapped = map_annotated_support_to_canonical_pool(row, corpus)
    assert mapped == {"p_exact"}
    assert unmapped == []


@pytest.mark.parametrize("policy", ["ordinary", "entity_conditioned"])
def test_both_matched_policies_execute_to_canonical_support_score_and_completion(
        tmp_path: Path, policy: str) -> None:
    question = "Which site did the cartographer of Veyra visit?"
    rows: list[dict[str, Any]] = [{"id": "p-route", "canonical_passage_id": "p-route",
        "source_document_id": "doc-route", "source_title": "Route Archive",
        "content": "Nilo Venn mapped the Veyra route with the cartographer.",
        "text": "Nilo Venn mapped the Veyra route with the cartographer."}]
    for index in range(7):
        content = f"Veyra route cartographer site visit reference {index} includes all question terms."
        rows.append({"id": f"p-note-{index}", "canonical_passage_id": f"p-note-{index}",
            "source_document_id": f"doc-note-{index}", "source_title": f"Reference Note {index}",
            "content": content, "text": content})
    rows.append({"id": "p-nilo", "canonical_passage_id": "p-nilo", "source_document_id": "doc-nilo",
        "source_title": "Nilo Venn", "content": "Nilo Venn founded Ardent Observatory after a visit.",
        "text": "Nilo Venn founded Ardent Observatory after a visit."})
    for index in range(8):
        rows.append({"id": f"p-noise-{index}", "canonical_passage_id": f"p-noise-{index}",
            "source_document_id": f"doc-noise-{index}", "source_title": f"Noise {index}",
            "content": f"Unrelated content {index}.", "text": f"Unrelated content {index}."})
    provider = FixtureAnswerProvider()
    investigator = Investigator(_write_corpus(tmp_path / f"canonical-score-{policy}.json", rows),
        provider=provider)
    result = investigator.investigate(question, strategy="entity_conditioned", entity_initial_retrieval_size=8,
        entity_follow_up_passages=3, entity_retrieval_policy=policy)
    case = EvaluationCase(f"canonical-{policy}", "fictional", "v1", question, "pooled",
        tuple({"id": row["id"], "text": row["text"]} for row in rows),
        reference_answers=(ANSWER,), answerable_from_complete_corpus=True,
        annotated_supporting_evidence=("p-route", "p-nilo"), category="bridge")
    scored = score_case(case, result, policy)
    assert result.decision == "ACT"
    assert scored["support_recall_initial"] == 0.5
    assert scored["support_recall_acquired"] == 1.0
    assert scored["complete_annotated_support_acquired"] is True
    assert scored["newly_complete_annotated_support"] is True
    assert scored["support_recall_visible"] == 1.0
    assert scored["exact_match"] is True
    assert any(item["canonical_passage_id"] == "p-nilo" and item["acquired_in_round"] == 2
        for item in result.evidence)
