from __future__ import annotations

import json
from pathlib import Path

import pytest

from packages.agent_core.contracts import DecisionAction, EvidenceReference, ResourceBudget
from packages.agent_core.investigator import Investigator
from packages.agent_core.providers import (
    DeterministicProvider,
    LocalProviderError,
    ProviderRequest,
    ProviderResponse,
)
from packages.agent_core.validation import EvidenceValidator, SemanticSupport

CORPUS = Path(__file__).parents[2] / "examples" / "investigation_corpus.json"


class SequenceProvider:
    def __init__(self, *responses: dict[str, object]) -> None:
        self.responses = list(responses)
        self.requests: list[ProviderRequest] = []

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        response = self.responses.pop(0)
        return ProviderResponse("fixture-model", response, "stop", raw_output=json.dumps(response))


class UsageSequenceProvider:
    def __init__(self, responses: list[tuple[dict[str, object], int | None, int | None]]) -> None:
        self.responses = list(responses)
        self.requests: list[ProviderRequest] = []

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        structured, prompt_tokens, output_tokens = self.responses.pop(0)
        metadata: dict[str, str] = {}
        if prompt_tokens is not None:
            metadata["prompt_eval_count"] = str(prompt_tokens)
        if output_tokens is not None:
            metadata["eval_count"] = str(output_tokens)
        return ProviderResponse("usage-fixture", structured, "stop", metadata=metadata,
                                raw_output=json.dumps(structured))


def act(text: str = "Valve V-7 was replaced on 12 March 2031.", aliases: list[str] | None = None) -> dict[str, object]:
    return {"decision": "ACT", "claims": [{"text": text, "evidence_aliases": ["E1"] if aliases is None else aliases}],
            "explanation": "The maintenance ticket records the replacement.",
            "requested_evidence": [], "escalation_reason": "", "uncertainty": {"evidence": "low"}}


def acquire(query: str) -> dict[str, object]:
    return {"decision": "ACQUIRE_INFORMATION", "claims": [], "explanation": "Need a detail.",
            "requested_evidence": [query], "escalation_reason": "", "uncertainty": {"evidence": "high"}}


def test_fixed_and_iterative_share_controller_contract_and_fixed_has_one_retrieval() -> None:
    provider = DeterministicProvider(act())
    investigator = Investigator(CORPUS, provider=provider)
    result = investigator.investigate("When was valve V-7 replaced?", strategy="fixed")
    assert result.decision == "ACT"
    assert result.claims[0].semantic_support is SemanticSupport.NOT_ASSESSED
    assert result.claims[0].citations_visible is True
    assert result.resource_usage["retrieval_calls"] == 1
    assert [event.event for event in result.trace.events].count("model_call") == 1


def test_fixed_and_iterative_report_the_applied_nondefault_output_limit() -> None:
    for strategy in ("fixed", "iterative"):
        provider = DeterministicProvider(act())
        result = Investigator(CORPUS, provider=provider).investigate(
            "When was valve V-7 replaced?", strategy=strategy, max_output_tokens=73)
        assert provider.requests[0].max_tokens == 73
        assert result.generation_configuration["application_output_token_limit"]["value"] == 73
        assert result.generation_configuration["effective_output_token_limit"]["value"] == 73


def test_historical_fixed_and_iterative_reject_new_direct_passage_options() -> None:
    provider = DeterministicProvider(act())
    investigator = Investigator(CORPUS, provider=provider)
    with pytest.raises(ValueError, match="not supported by fixed"):
        investigator.investigate("When was valve V-7 replaced?", strategy="fixed", initial_passages=-5)
    with pytest.raises(ValueError, match="not supported by iterative"):
        investigator.investigate("When was valve V-7 replaced?", strategy="iterative", additional_passages=1)
    assert provider.requests == []


def test_fixed_strategy_does_not_perform_follow_up() -> None:
    provider = DeterministicProvider(acquire("never find this phrase"))
    result = Investigator(CORPUS, provider=provider).investigate(
        "What happened at the workshop?", strategy="fixed", fixed_retrieval_size=2,
    )
    assert result.decision == "DEFER"
    assert result.reason_code == "fixed_retrieval_complete"
    assert result.resource_usage["retrieval_calls"] == 1
    assert len(provider.requests) == 1


def test_iterative_reasons_over_accumulated_evidence_after_empty_follow_up() -> None:
    provider = SequenceProvider(acquire("zzuniquephrase absent from corpus"), act())
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative", initial_retrieval_size=3,
    )
    assert result.decision == "ACT"
    assert result.resource_usage["retrieval_calls"] == 2
    assert result.resource_usage["evidence_count"] > 0
    assert result.claims[0].citations_visible is True
    assert result.trace.events[-1].event == "decision"
    assert "no_matching_evidence" in result.reason or any(
        "no_matching_evidence" in (event.outcome_code or "") for event in result.trace.events
    )


def test_forced_follow_up_uses_shared_investigator_without_evaluation_labels() -> None:
    provider = SequenceProvider(act(), act())
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative", max_follow_up_retrievals=1,
        force_follow_up_once=True,
    )
    assert result.resource_usage["retrieval_calls"] == 2
    assert result.resource_usage["model_calls"] == 2
    assert result.execution_configuration["forced_follow_up_query_rule"].startswith(
        "question-evidence-content-terms-v2: question plus"
    )
    serialized_requests = json.dumps([request.context for request in provider.requests])
    assert "supporting_evidence_sets" not in serialized_requests
    tool_events = [event for event in result.trace.events if event.event == "tool_call"]
    assert len(tool_events) == 2
    assert "fixed follow-up rule" in tool_events[-1].purpose


def test_repeated_retrieval_request_keeps_a_valid_cited_candidate() -> None:
    repeated: dict[str, object] = {
        "decision": "ACQUIRE_INFORMATION",
        "claims": [{"text": "Valve V-7 was replaced on 12 March 2031.", "evidence_aliases": ["E1"]}],
        "explanation": "The visible ticket records the date.",
        "requested_evidence": ["When was valve V-7 replaced?"],
        "escalation_reason": "",
        "uncertainty": {"evidence": "medium"},
    }
    result = Investigator(CORPUS, provider=SequenceProvider(repeated)).investigate(
        "When was valve V-7 replaced?", strategy="iterative",
    )
    assert result.decision == "ACT"
    assert result.reason_code == "repeated_query_candidate_retained"
    assert result.resource_usage["retrieval_attempts"] == 1
    assert result.claims[0].citations_visible is True


def test_repeated_query_echo_candidate_is_not_promoted_to_act() -> None:
    echo: dict[str, object] = {
        "decision": "ACQUIRE_INFORMATION",
        "claims": [{"text": "When was valve V-7 replaced?", "evidence_aliases": ["E1"]}],
        "explanation": "The visible evidence.",
        "requested_evidence": ["When was valve V-7 replaced?"],
        "escalation_reason": "",
        "uncertainty": {},
    }
    result = Investigator(CORPUS, provider=SequenceProvider(echo)).investigate(
        "When was valve V-7 replaced?", strategy="iterative",
    )
    assert result.decision == "DEFER"
    assert result.answer is None
    assert result.reason_code == "repeated_query_rejected"


def test_investigation_does_not_mutate_caller_budget_and_reports_effective_iterations() -> None:
    budget = ResourceBudget(max_iterations=1)
    original = dict(vars(budget))
    result = Investigator(CORPUS, provider=DeterministicProvider(act())).investigate(
        "When was valve V-7 replaced?", strategy="fixed", budget=budget,
    )
    assert vars(budget) == original
    assert result.execution_configuration["requested_max_controller_iterations"] == 1
    assert result.execution_configuration["max_controller_iterations"] > 1


def test_iterative_zero_follow_up_uses_fixed_action_prompt_and_schema() -> None:
    provider = DeterministicProvider(act())
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative", max_follow_up_retrievals=0,
    )
    assert result.strategy == "iterative"
    assert result.prompt_identity["version"] == "investigator-fixed-v1"
    assert result.execution_configuration["max_follow_up_retrievals"] == 0
    schema = json.loads(provider.requests[0].output_schema)
    assert "ACQUIRE_INFORMATION" not in schema["properties"]["decision"]["enum"]


def test_repeated_request_uses_one_bounded_fixed_terminal_call_and_tracks_visibility() -> None:
    result = Investigator(CORPUS, provider=SequenceProvider(
        acquire("When was valve V-7 replaced?"), act(),
    )).investigate("When was valve V-7 replaced?", strategy="iterative")
    assert result.decision == "ACT"
    assert result.reason_code == "repeated_query_terminal_reasoning"
    model_event = next(event for event in result.trace.events if event.event == "model_call")
    model_events = [event for event in result.trace.events if event.event == "model_call"]
    assert len(model_events) == 2
    assert all(event.calls == 1 for event in model_events)
    assert [event.prompt_version for event in model_events] == [
        "investigator-iterative-v1", "investigator-fixed-v1",
    ]
    assert model_event is model_events[0]
    assert result.evidence[0]["model_visible_in_calls"] == [1, 2]


def test_terminal_invalid_response_counts_provider_response_and_usage() -> None:
    invalid: dict[str, object] = {"not_a_decision": True}
    result = Investigator(CORPUS, provider=UsageSequenceProvider([
        (acquire("When was valve V-7 replaced?"), 700, 120),
        (invalid, 800, 90),
    ])).investigate("When was valve V-7 replaced?", strategy="iterative")
    assert result.resource_usage["provider_invocations"] == 2
    assert result.resource_usage["successful_provider_responses"] == 2
    assert result.resource_usage["invalid_model_outputs"] == 1
    assert result.resource_usage["tokens"] == 1710
    model_events = [event for event in result.trace.events if event.event == "model_call"]
    assert len(model_events) == 2
    assert [event.total_tokens for event in model_events] == [820, 890]
    assert model_events[-1].validation_outcome == "invalid"


def test_retryable_retrieval_failure_is_traced_and_counted(monkeypatch) -> None:
    from packages.agent_core.contracts import ToolFailure, ToolResult
    from packages.agent_core.retrieval_bm25 import BM25EvidenceTool

    original = BM25EvidenceTool.invoke
    calls = 0

    def fail_once(self, arguments, context):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ToolResult(self.contract.name, {}, failure=ToolFailure("temporary", "retry", True))
        return original(self, arguments, context)

    monkeypatch.setattr(BM25EvidenceTool, "invoke", fail_once)
    result = Investigator(CORPUS, provider=DeterministicProvider(act())).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
    )
    assert result.decision == "ACT"
    assert result.resource_usage["retrieval_attempts"] == 2
    assert result.resource_usage["completed_retrievals"] == 1
    assert result.resource_usage["failed_retrievals"] == 1
    assert result.resource_usage["retrieval_retries"] == 1
    assert any(event.event == "retry_scheduled" for event in result.trace.events)


def test_invalid_question_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        Investigator(CORPUS, provider=DeterministicProvider(act())).investigate(" ")


def test_citation_and_semantic_assessment_are_independent() -> None:
    from packages.agent_core.validation import DecisionReport

    reference = EvidenceReference("source", "record-1", "text", "v1", 0)
    validator = EvidenceValidator()
    claim = validator.validate_claim("A false statement", (reference,),
                                     known_references=(reference,), visible_references=(reference,))
    assert claim.citations_present
    assert claim.citation_ids_valid is True
    assert claim.citations_visible is True
    assert claim.semantic_support is SemanticSupport.NOT_ASSESSED
    assert claim.supported is None
    assert validator.validate_claim("x", ()).citations_present is False
    assert validator.validate_claim("x", (reference,), known_references=()).citation_ids_valid is False
    assert validator.validate_claim("x", (reference,), known_references=(reference,),
                                    visible_references=()).citations_visible is False
    assert validator.validate_claim("x", (reference,), semantic_support=SemanticSupport.UNSUPPORTED).supported is False
    assert validator.validate_claim("x", (reference,), semantic_support=SemanticSupport.INCONCLUSIVE).semantic_support is SemanticSupport.INCONCLUSIVE
    assessed_unsupported = validator.validate_claim(
        "A false statement", (reference,), known_references=(reference,),
        visible_references=(reference,), semantic_support=SemanticSupport.UNSUPPORTED,
    )
    with pytest.raises(ValueError, match="adverse semantic assessment"):
        validator.validate_decision_report(DecisionReport(DecisionAction.ACT, (assessed_unsupported,)))


def test_question_echo_is_invalid_candidate_output() -> None:
    provider = DeterministicProvider(act("When was valve V-7 replaced?"))
    result = Investigator(CORPUS, provider=provider).investigate("When was valve V-7 replaced?", strategy="fixed")
    assert result.decision == "DEFER"
    assert result.reason_code == "invalid_model_report"


@pytest.mark.parametrize("aliases", [[], ["E99"]])
def test_missing_or_unknown_citation_is_rejected(aliases: list[str]) -> None:
    result = Investigator(CORPUS, provider=DeterministicProvider(act(aliases=aliases))).investigate(
        "When was valve V-7 replaced?", strategy="fixed"
    )
    assert result.decision == "DEFER"
    assert result.reason_code == "invalid_model_report"


def test_cli_human_and_json_outputs_share_investigation_result(monkeypatch, capsys) -> None:
    from packages.agent_core import cli

    result = Investigator(CORPUS, provider=DeterministicProvider(act())).investigate(
        "When was valve V-7 replaced?", strategy="fixed"
    )

    class FakeInvestigator:
        def __init__(self, *args, **kwargs):
            pass

        def investigate(self, *args, **kwargs):
            return result

    monkeypatch.setattr(cli, "Investigator", FakeInvestigator)
    assert cli.main(["investigate", "A question", "--strategy", "fixed"]) == 0
    human = capsys.readouterr().out
    assert "Decision: ACT" in human and "semantic_support=not_assessed" in human
    assert cli.main(["investigate", "A question", "--strategy", "fixed", "--json"]) == 0
    structured = json.loads(capsys.readouterr().out)
    assert structured == json.loads(json.dumps(result.to_dict()))


def test_cli_json_preserves_execution_failure_as_structured_result(monkeypatch, capsys) -> None:
    from packages.agent_core import cli

    class FailingProvider:
        def generate(self, request):
            raise LocalProviderError("server unavailable")

    result = Investigator(CORPUS, provider=FailingProvider()).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
    )

    class FailedInvestigator:
        def __init__(self, *args, **kwargs):
            pass

        def investigate(self, *args, **kwargs):
            return result

    monkeypatch.setattr(cli, "Investigator", FailedInvestigator)
    assert cli.main(["investigate", "A question", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["decision"] == "DEFER"
    assert output["reason_code"] == "reasoning_failure"
    assert output["trace"]


def test_cli_rejects_follow_up_above_documented_maximum() -> None:
    from packages.agent_core import cli

    with pytest.raises(SystemExit) as error:
        cli.main(["investigate", "question", "--max-follow-up-retrievals", "9"])
    assert error.value.code == 2


def test_provider_failure_is_reported_without_fabricating_an_answer() -> None:
    class FailingProvider:
        def generate(self, request):
            raise LocalProviderError("local model server is unavailable")

    result = Investigator(CORPUS, provider=FailingProvider()).investigate(
        "When was valve V-7 replaced?", strategy="fixed"
    )
    assert result.decision == "DEFER"
    assert result.answer is None
    assert result.reason_code == "reasoning_failure"
    assert "server is unavailable" in result.reason
    model_call = next(event for event in result.trace.events if event.event == "model_call")
    assert model_call.success is False


def test_token_budget_preflight_rejects_large_prompt_before_provider_call() -> None:
    provider = DeterministicProvider(act())
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
        budget=ResourceBudget(max_tool_calls=5, max_tokens=200, max_seconds=10),
    )
    assert result.decision == "DEFER"
    assert result.reason_code == "prompt_budget_rejected"
    assert provider.requests == []
    event = next(event for event in result.trace.events if event.event == "model_call")
    assert event.success is False and event.failure_code == "prompt_budget_rejected"
    assert event.calls == 0 and event.provider_invoked is False
    assert result.resource_usage["provider_invocations"] == 0
    assert result.resource_usage["pre_execution_rejections"] == 1
    assert result.resource_usage["shared_operations_used"] == 1
    assert result.resource_usage["known_token_subtotal"] == 0
    assert result.resource_usage["evidence_count"] > 0


def test_default_budget_completes_two_follow_up_cycles_with_provider_usage() -> None:
    provider = UsageSequenceProvider([
        (acquire("bearing service record"), 1002, 100),
        (acquire("parts dispatch record"), 2100, 218),
        (act("Valve V-7 was replaced on 12 March 2031."), 1930, 124),
    ])
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative",
    )
    assert result.decision == "ACT"
    assert result.resource_usage["provider_invocations"] == 3
    assert result.resource_usage["tokens"] == 5474
    assert result.resource_usage["pre_execution_rejections"] == 0
    assert result.execution_configuration["effective_budget"]["max_tokens"] == 12_000
    assert result.execution_configuration["max_follow_up_retrievals"] == 2
    request_timeout = provider.requests[0].timeout_seconds
    assert request_timeout is not None and 0 < request_timeout <= 180


def test_budget_rejects_follow_up_after_successful_call_without_losing_evidence() -> None:
    provider = UsageSequenceProvider([(acquire("bearing service record"), 3000, 500)])
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative",
        budget=ResourceBudget(max_tool_calls=10, max_tokens=4_000, max_seconds=30),
    )
    assert result.decision == "DEFER"
    assert result.reason_code == "prompt_budget_rejected"
    assert len(provider.requests) == 1
    assert result.resource_usage["provider_invocations"] == 1
    assert result.resource_usage["pre_execution_rejections"] == 1
    assert result.resource_usage["tokens"] == 3500
    assert result.resource_usage["evidence_count"] > 0


def test_invalid_output_keeps_reported_usage_and_counts_provider_response() -> None:
    provider = UsageSequenceProvider([
        ({"decision": "ACT", "claims": "malformed"}, 1102, 89),
    ])
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
    )
    assert result.decision == "DEFER"
    assert result.resource_usage["provider_invocations"] == 1
    assert result.resource_usage["successful_provider_responses"] == 1
    assert result.resource_usage["invalid_model_outputs"] == 1
    assert result.resource_usage["tokens"] == 1191
    assert result.resource_usage["reported_token_usage_incomplete"] is False


def test_mixed_known_and_unknown_usage_preserves_known_subtotal() -> None:
    provider = UsageSequenceProvider([
        (acquire("bearing record"), 1002, 100),
        (act(), None, None),
    ])
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative",
    )
    assert result.resource_usage["provider_invocations"] == 2
    assert result.resource_usage["tokens"] is None
    assert result.resource_usage["known_token_subtotal"] == 1102
    assert result.resource_usage["reported_token_usage_incomplete"] is True


@pytest.mark.parametrize("budget", [
    ResourceBudget(max_tokens=-1),
    ResourceBudget(max_seconds=float("nan")),
    ResourceBudget(max_seconds=float("inf")),
    ResourceBudget(max_tool_calls=-1),
])
def test_invalid_resource_budgets_are_rejected(budget: ResourceBudget) -> None:
    with pytest.raises(ValueError, match="budget|Budget|non-negative|finite"):
        Investigator(CORPUS, provider=DeterministicProvider(act())).investigate("question", budget=budget)


def test_maximum_supported_follow_up_configuration_is_accepted() -> None:
    result = Investigator(CORPUS, provider=DeterministicProvider(act())).investigate(
        "When was valve V-7 replaced?", max_follow_up_retrievals=8,
    )
    assert result.execution_configuration["max_follow_up_retrievals"] == 8
    assert result.execution_configuration["max_controller_iterations"] >= 9


def test_prompt_identity_is_versioned_and_strategy_specific() -> None:
    from packages.agent_core.reasoning import (
        HISTORICAL_REASONING_PROMPT_SHA256,
        INVESTIGATOR_FIXED_PROMPT_VERSION,
        INVESTIGATOR_FIXED_SYSTEM_PROMPT,
        INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
    )

    assert HISTORICAL_REASONING_PROMPT_SHA256 == "5b0e5d0d5f3a32c68fa8d4084a45ebef1be0f71a01db403f1e39ce309ab1592b"
    assert INVESTIGATOR_FIXED_PROMPT_VERSION == "investigator-fixed-v1"
    assert INVESTIGATOR_ITERATIVE_PROMPT_VERSION == "investigator-iterative-v1"
    assert "request additional evidence" not in INVESTIGATOR_FIXED_SYSTEM_PROMPT
    fixed_provider = DeterministicProvider(act())
    fixed = Investigator(CORPUS, provider=fixed_provider).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
    )
    assert fixed.prompt_identity["version"] == INVESTIGATOR_FIXED_PROMPT_VERSION
    import hashlib
    assert fixed.prompt_identity["content_sha256"] == hashlib.sha256(INVESTIGATOR_FIXED_SYSTEM_PROMPT.encode()).hexdigest()
    fixed_request = fixed_provider.requests[0]
    fixed_messages = fixed_request.context["messages"]
    assert isinstance(fixed_messages, list) and isinstance(fixed_messages[0], dict)
    assert fixed_messages[0]["content"] == INVESTIGATOR_FIXED_SYSTEM_PROMPT
    fixed_schema = json.loads(fixed_request.output_schema)
    fixed_decisions = fixed_schema["properties"]["decision"]["enum"]
    assert isinstance(fixed_decisions, list) and "ACQUIRE_INFORMATION" not in fixed_decisions
    iterative_provider = DeterministicProvider(acquire("another record"))
    iterative = Investigator(CORPUS, provider=iterative_provider).investigate(
        "When was valve V-7 replaced?", strategy="iterative",
    )
    assert iterative.prompt_identity["version"] == INVESTIGATOR_ITERATIVE_PROMPT_VERSION
    iterative_messages = iterative_provider.requests[0].context["messages"]
    assert isinstance(iterative_messages, list) and isinstance(iterative_messages[0], dict)
    assert iterative_messages[0]["content"] != INVESTIGATOR_FIXED_SYSTEM_PROMPT


def test_structured_evidence_and_effective_configuration_are_serialized() -> None:
    result = Investigator(CORPUS, provider=DeterministicProvider(act())).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
    )
    serialized = result.to_dict()
    assert serialized["execution_configuration"]["retrieval_implementation"] == "BM25Retriever"
    assert serialized["generation_configuration"]["temperature"]["status"] == "unknown_provider_default"
    assert serialized["prompt_identity"]["version"] == "investigator-fixed-v1"
    assert serialized["evidence"]
    assert {"evidence_id", "reference", "content", "acquired_in_round", "retrieval_score",
            "model_visible_in_calls"} <= set(serialized["evidence"][0])


@pytest.mark.parametrize("citation_ids,citation_status", [(["E1"], "valid_visible"), (["E99"], "invalid")])
def test_provisional_candidate_is_retained_separately_from_final_answer(citation_ids, citation_status):
    from packages.agent_core.reasoning import PROVISIONAL_CANDIDATE_PROMPT_VERSION

    response = {"provisional_candidate": "12 March 2031", "candidate_citation_ids": citation_ids,
        "self_reported_probability_correct": 0.75, "recommended_action": "DEFER",
        "rationale": "Could not verify all details."}
    provider = SequenceProvider(response)
    result = Investigator(CORPUS, provider=provider).investigate(
        "When was valve V-7 replaced?", strategy="fixed",
        reasoning_prompt_variant=PROVISIONAL_CANDIDATE_PROMPT_VERSION,
    )
    serialized = result.to_dict()
    assert result.decision == "DEFER"
    assert result.answer is None
    assert result.provisional_candidate is not None
    assert result.provisional_candidate["answer"] == "12 March 2031"
    assert result.provisional_candidate["citation_status"] == citation_status
    assert result.prompt_identity["version"] == PROVISIONAL_CANDIDATE_PROMPT_VERSION
    assert serialized["provisional_candidate"]["recommended_action"] == "DEFER"
    invocation = next(event for event in result.trace.events if event.event == "model_call")
    assert invocation.provisional_candidate is not None
    assert invocation.provisional_candidate["answer"] == "12 March 2031"
    messages = provider.requests[0].context["messages"]
    assert isinstance(messages, list) and isinstance(messages[0], dict)
    assert "Choose ACT when visible evidence supports a concise direct answer" in messages[0]["content"]
