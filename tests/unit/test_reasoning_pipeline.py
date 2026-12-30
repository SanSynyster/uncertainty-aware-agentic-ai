"""Deterministic evidence-context and grounded-reasoning contract fixtures."""

from __future__ import annotations

import pytest

from packages.agent_core.contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    ResourceBudget,
    ToolResult,
)
from packages.agent_core.evidence_context import build_evidence_context
from packages.agent_core.orchestration import BM25InvestigationStrategy
from packages.agent_core.providers import (
    DeterministicProvider,
    LocalProviderError,
    ProviderResponse,
)
from packages.agent_core.reasoning import EvidenceGroundedReasoner
from packages.agent_core.validation import SemanticSupport


def reference(key: str = "1->2", snapshot: int = 35) -> EvidenceReference:
    return EvidenceReference("edges.csv", key, "edge", "elliptic-v1", snapshot, lineage=("hash",))


def context(*, max_records: int = 64, max_bytes: int = 12_000):
    refs = (reference(), reference("2->3"))
    records = ({"edge": [1, 2]}, {"edge": [2, 3]})
    return build_evidence_context(refs, records, snapshot=35, dataset_version="elliptic-v1", tool_calls=2, max_records=max_records, max_bytes=max_bytes)


def reason(response: dict[str, object], **limits: int):
    return EvidenceGroundedReasoner(DeterministicProvider(response)).reason("describe observable edges", context(**limits))


def test_supported_act_is_resolved_to_canonical_provenance() -> None:
    result = reason({"decision": "ACT", "claims": [{"text": "An observed edge connects the two records.", "evidence_aliases": ["E1"]}], "explanation": "limited finding", "requested_evidence": [], "escalation_reason": "", "uncertainty": {}})
    assert result.report.decision is DecisionAction.ACT
    assert result.report.claims[0].semantic_support is SemanticSupport.NOT_ASSESSED
    assert result.report.claims[0].citations_visible is True
    assert result.report.claims[0].references[0].record_key == "1->2"


def test_defer_and_acquire_information_semantics_are_distinct() -> None:
    defer = reason({"decision": "DEFER", "claims": [], "explanation": "Evidence is insufficient.", "requested_evidence": [], "escalation_reason": "", "uncertainty": {"evidence": "insufficient"}})
    acquire = reason({"decision": "ACQUIRE_INFORMATION", "claims": [], "explanation": "A further permitted page is needed.", "requested_evidence": ["next adjacency page"], "escalation_reason": "", "uncertainty": {}})
    assert defer.report.decision is DecisionAction.DEFER
    assert acquire.report.decision is DecisionAction.ACQUIRE_INFORMATION


def test_compact_uncertainty_string_is_normalised() -> None:
    result = reason({"decision": "DEFER", "claims": [], "explanation": "Evidence is insufficient.", "requested_evidence": [], "escalation_reason": "", "uncertainty": "insufficient evidence"})
    assert result.uncertainty == {"summary": "insufficient evidence"}


def test_grounded_escalation_and_contradiction_fixture() -> None:
    result = reason({"decision": "ESCALATE", "claims": [{"text": "The observations are contradictory.", "evidence_aliases": ["E1", "E2"]}], "explanation": "Human review is needed.", "requested_evidence": [], "escalation_reason": "Contradictory observed records require review.", "uncertainty": {"evidence": "contradictory"}})
    assert result.report.decision is DecisionAction.ESCALATE
    assert len(result.report.claims[0].references) == 2


def test_unsupported_act_and_fabricated_alias_fail_closed() -> None:
    with pytest.raises(ValueError):
        reason({"decision": "ACT", "claims": [{"text": "This caused illicit activity.", "evidence_aliases": []}], "explanation": "unsupported", "requested_evidence": [], "escalation_reason": "", "uncertainty": {}})
    with pytest.raises(ValueError):
        reason({"decision": "ACT", "claims": [{"text": "Observed.", "evidence_aliases": ["E99"]}], "explanation": "fabricated", "requested_evidence": [], "escalation_reason": "", "uncertainty": {}})


def test_duplicate_and_truncated_context_are_explicit() -> None:
    refs = (reference(), reference(), reference("2->3"))
    records = ({"edge": [1, 2]}, {"edge": [1, 2]}, {"edge": [2, 3]})
    built = build_evidence_context(refs, records, snapshot=35, dataset_version="elliptic-v1", max_records=1)
    assert built.truncated
    assert built.omitted_records == 1
    assert built.context_bytes > 0


def test_wrong_snapshot_is_rejected_before_reasoning() -> None:
    with pytest.raises(ValueError, match="observation boundary"):
        build_evidence_context((reference(snapshot=36),), ({"edge": [1, 2]},), snapshot=35, dataset_version="elliptic-v1")


def test_prompt_budget_guard_rejects_before_provider_call() -> None:
    provider = DeterministicProvider({"decision": "DEFER", "claims": [], "explanation": "", "requested_evidence": [], "escalation_reason": "", "uncertainty": {}})
    provider.num_ctx = 8
    called = False

    def unexpected(_request):
        nonlocal called
        called = True
        raise AssertionError("provider must not be called when conservative estimate exceeds num_ctx")

    provider.generate = unexpected
    with pytest.raises(ValueError, match="budget estimate exceeds"):
        EvidenceGroundedReasoner(provider).reason("objective", context())
    assert called is False


def test_truncated_generation_is_rejected_as_incomplete_output():
    class TruncatedProvider:
        num_ctx = 4096

        def generate(self, _request):
            return ProviderResponse("fixture", {"decision": "DEFER"}, "length", raw_output='{"decision":"DEFER"}', metadata={"done_reason": "length"})

    with pytest.raises(ValueError, match="truncated") as raised:
        EvidenceGroundedReasoner(TruncatedProvider()).reason("objective", context())
    assert raised.value.stage == "generation_limit"
    assert raised.value.raw_output == '{"decision":"DEFER"}'


def test_truncated_invalid_json_preserves_usage_and_terminates_unscored():
    class TruncatedProvider:
        num_ctx = 4096

        def generate(self, _request):
            raise LocalProviderError(
                "truncated JSON response", stage="generation_limit",
                raw_output='{"message":{"content":"{\\"decision\\":"',
                metadata={"prompt_eval_count": "10", "eval_count": "4", "done_reason": "length"},
            )

    refs = (reference(), reference("2->3"))
    records = ({"edge": [1, 2]}, {"edge": [2, 3]})
    evidence_context = build_evidence_context(refs, records, snapshot=35, dataset_version="elliptic-v1")
    state = AgentState(
        "describe observable edges",
        ExecutionContext("fixture", "elliptic-v1", 35, (35,)),
        BudgetLedger(ResourceBudget(max_tokens=4096)),
    )
    strategy = BM25InvestigationStrategy("fixture_tool", "fixture", "search evidence", EvidenceGroundedReasoner(TruncatedProvider()))
    strategy.next_action(state)
    canonical_ids = tuple(f"{ref.source}:{ref.record_key}:{ref.field}:snapshot:{ref.snapshot}" for ref in refs)
    result = ToolResult("fixture_tool", {
        "evidence_context": evidence_context,
        "retrieval_metadata": {"outcome_code": "results_returned"},
        "retrieved_references": refs,
        "retrieved_records": records,
        "retrieved_canonical_ids": canonical_ids,
        "acquired_references": refs,
        "acquired_records": records,
        "retrieval_alias_map": (),
    })
    strategy.observe(state, result)
    summary = state.investigation_summary
    assert summary["termination_reason"] == "generation_limit_truncated"
    assert summary["reported_reasoning_tokens"] == 14
    assert summary["unknown_reasoning_usage_count"] == 0
    assert summary["raw_model_output"] == '{"message":{"content":"{\\"decision\\":"'
