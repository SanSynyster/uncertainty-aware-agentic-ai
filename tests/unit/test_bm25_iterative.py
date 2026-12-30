"""Synthetic multi-round integration tests through controller and BM25 tool."""

from __future__ import annotations

import json

from packages.agent_core.contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    ResourceBudget,
    ToolFailure,
    ToolResult,
)
from packages.agent_core.controller import ExecutionController
from packages.agent_core.orchestration import BM25InvestigationStrategy
from packages.agent_core.providers import ProviderResponse
from packages.agent_core.reasoning import (
    INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
    EvidenceGroundedReasoner,
)
from packages.agent_core.retrieval_bm25 import BM25EvidenceTool, BM25Retriever
from packages.agent_core.tools import ToolRegistry
from packages.agent_core.validation import EvidenceValidator

CASE, VERSION = "case-synthetic", "synthetic-v1"


def make_ref(key, snapshot=3):
    return EvidenceReference("fixture.jsonl", key, "summary", VERSION, snapshot, lineage=(f"lineage-{key}",))


def report(decision="ACT", *, aliases=("E1",), follow_up=()):
    return {
        "decision": decision,
        "claims": [{"text": "A synthetic observation is supported.", "evidence_aliases": list(aliases)}] if aliases else [],
        "explanation": "synthetic fixture",
        "requested_evidence": list(follow_up),
        "escalation_reason": "synthetic review" if decision == "ESCALATE" else "",
        "uncertainty": {},
    }


class SequenceProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        body = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        return ProviderResponse("synthetic-sequence", body, "stop", raw_output=json.dumps(body))


def run(records, responses, *, query="suspicious", snapshots=None, allowed=(3,), top_k=10,
        max_rounds=2, max_reasoning=4, max_records=64, max_bytes=12_000,
        max_query_chars=512, budget=None, prompt_variant="evidence-grounded-json-v1"):
    snapshots = snapshots or [3] * len(records)
    refs = tuple(make_ref(f"r{i}", snapshot) for i, snapshot in enumerate(snapshots))
    retriever = BM25Retriever(refs, records, dataset_version=VERSION, snapshot=3)
    tool = BM25EvidenceTool(retriever, case_id=CASE, max_top_k=max(1, top_k), max_context_records=max_records, max_context_bytes=max_bytes)
    registry = ToolRegistry()
    registry.register(tool)
    provider = SequenceProvider(responses)
    strategy = BM25InvestigationStrategy(
        tool.contract.name, CASE, query, EvidenceGroundedReasoner(provider, prompt_variant=prompt_variant), top_k=top_k,
        max_acquisition_rounds=max_rounds, max_reasoning_calls=max_reasoning,
        max_query_chars=max_query_chars, max_context_records=max_records, max_context_bytes=max_bytes,
    )
    state = AgentState("investigate synthetic evidence", ExecutionContext(CASE, VERSION, 3, tuple(allowed)), BudgetLedger(budget or ResourceBudget()))
    trace = ExecutionController(registry).run(state, strategy)
    return state, trace, provider


def test_top_k_zero_is_terminal_and_does_not_reason_on_empty_context():
    state, trace, provider = run([{"summary": "suspicious transfer"}], [report()], top_k=0)
    retrieval = next(event for event in trace.events if event.event == "tool_call")
    assert retrieval.outcome_code == "top_k_excluded_all"
    assert (retrieval.retrieval_total_matches, retrieval.retrieval_returned_count, retrieval.retrieval_excluded_by_top_k) == (1, 0, 1)
    assert provider.requests == []
    assert state.decision_reason == "top_k_excluded_all"


def test_iterative_acquire_retrieves_new_record_and_preserves_claim_references():
    acquire_first = report("ACQUIRE_INFORMATION", aliases=("E1",), follow_up=("transfer",))
    final = report("ACT", aliases=("E2",))
    state, trace, provider = run([{"summary": "suspicious anomaly"}, {"summary": "transfer pattern"}], [acquire_first, final])
    assert state.decision is DecisionAction.ACT
    assert len(provider.requests) == 2
    calls = [event for event in trace.events if event.event == "tool_call"]
    assert [event.query for event in calls] == ["suspicious", "transfer"]
    assert [event.newly_acquired_evidence_count for event in calls] == [1, 1]
    assert [claim.references[0].record_key for claim in state.decision_report.claims] == ["r1"]
    assert state.claims == [state.decision_report.claims[0].text]
    assert state.investigation_summary["unique_evidence_count"] == 2
    assert state.investigation_summary["completeness"] == "bounded_searches_not_exhaustive"
    assert state.investigation_summary["rounds"][0]["claims"][0]["canonical_evidence_ids"] == ("fixture.jsonl:r0:summary:snapshot:3",)


def test_duplicate_second_round_reasons_again_over_accumulated_evidence():
    acquire_first = report("ACQUIRE_INFORMATION", follow_up=("transfer",))
    state, trace, provider = run([{"summary": "suspicious transfer"}], [acquire_first, report()])
    assert state.decision is DecisionAction.ACT
    assert len(provider.requests) == 2
    assert state.investigation_summary["unique_evidence_count"] == 1
    assert state.investigation_summary["rounds"][1]["newly_acquired_evidence_count"] == 0
    assert state.investigation_summary["rounds"][1]["acquisition_outcome_code"] == "duplicate_evidence"


def test_failed_follow_up_preserves_prior_evidence_for_reasoning(monkeypatch):
    original = BM25EvidenceTool.invoke
    calls = 0

    def fail_second(tool, arguments, context):
        nonlocal calls
        calls += 1
        if calls == 2:
            return ToolResult(tool.contract.name, {}, failure=ToolFailure("fixture_failure", "follow-up failed"))
        return original(tool, arguments, context)

    monkeypatch.setattr(BM25EvidenceTool, "invoke", fail_second)
    state, trace, provider = run(
        [{"summary": "suspicious transfer"}],
        [report("ACQUIRE_INFORMATION", follow_up=("missing detail",)), report("ACT")],
    )
    assert state.decision is DecisionAction.ACT
    assert len(state.evidence) == 1
    assert len(provider.requests) == 2
    failed = [event for event in trace.events if event.event == "tool_call"][1]
    assert failed.success is False and failed.failure_code == "fixture_failure"


def test_tool_and_reasoning_call_budgets_stop_follow_ups():
    first = report("ACQUIRE_INFORMATION", follow_up=("transfer",))
    tool_limited, trace, provider = run(
        [{"summary": "suspicious"}, {"summary": "transfer"}], [first, report()],
        budget=ResourceBudget(max_tool_calls=1),
    )
    assert tool_limited.decision_reason == "model_call_budget_exhausted"
    assert len(provider.requests) == 0
    assert trace.events[-1].event == "decision"
    assert tool_limited.investigation_summary["termination_reason"] == "model_call_budget_exhausted"

    reasoning_limited, _, limited_provider = run(
        [{"summary": "suspicious"}, {"summary": "transfer"}], [first, report()], max_reasoning=1
    )
    assert reasoning_limited.decision_reason == "reasoning_call_limit_reached"
    assert len(limited_provider.requests) == 1
    assert reasoning_limited.budget.tool_calls == 2

    iteration_limited, iteration_trace, _ = run(
        [{"summary": "suspicious"}, {"summary": "transfer"}], [first, report()],
        budget=ResourceBudget(max_iterations=1),
    )
    terminal = next(event for event in iteration_trace.events if event.event == "terminal_override")
    assert iteration_limited.decision is DecisionAction.DEFER
    assert iteration_limited.decision_reason == "iteration_budget_exhausted"
    assert iteration_limited.decision_report.decision is DecisionAction.DEFER
    assert terminal.proposed_decision == "DEFER" or terminal.proposed_decision == "ACQUIRE_INFORMATION"


def test_unauthorized_follow_up_and_malformed_query_are_rejected():
    first = report("ACQUIRE_INFORMATION", follow_up=("secret",))
    unauthorized, _, provider = run(
        [{"summary": "suspicious public"}, {"summary": "secret material"}], [first, report()],
        snapshots=[3, 2], allowed=(3,),
    )
    assert unauthorized.decision is DecisionAction.ACT
    assert unauthorized.investigation_summary["rounds"][1]["outcome_code"] == "no_matching_evidence"
    assert len(provider.requests) == 2
    assert "secret material" not in json.dumps(unauthorized.investigation_summary)

    malformed, _, malformed_provider = run(
        [{"summary": "suspicious"}, {"summary": "long query"}],
        [report("ACQUIRE_INFORMATION", follow_up=("too-long",)), report()], max_query_chars=5,
    )
    assert malformed.decision_reason == "malformed_follow_up_query"
    assert len(malformed_provider.requests) == 1


def test_conversion_to_defer_revalidates_and_drops_unsupported_claims():
    invalid_claim = {**report("ACQUIRE_INFORMATION", follow_up=("transfer",)), "claims": [{"text": "unsupported", "evidence_aliases": []}]}
    state, _, _ = run([{"summary": "suspicious"}], [invalid_claim], max_rounds=1)
    assert state.decision is DecisionAction.DEFER
    assert state.decision_reason == "retrieval_limit_reached"
    assert state.decision_report.claims == ()
    EvidenceValidator().validate_decision_report(state.decision_report)


def test_accumulated_context_limits_claim_links_and_repeatability():
    first = report("ACQUIRE_INFORMATION", follow_up=("transfer",))
    last = report("ACT", aliases=("E1",))
    args = ([{"summary": "suspicious first"}, {"summary": "transfer second"}], [first, last])
    one = run(*args, max_records=1)
    two = run(*args, max_records=1)
    assert one[0].decision is DecisionAction.ACT
    assert len(one[2].requests) == 2
    assert one[0].investigation_summary["acquired_evidence"]["unique_count"] == 2
    assert one[0].investigation_summary["model_visible_evidence"]["unique_count"] == 1
    assert one[0].investigation_summary["rounds"][1]["accumulated_context_excluded_count"] == 1
    assert one[0].investigation_summary["rounds"][1]["candidate_context_canonical_ids"] == one[0].investigation_summary["rounds"][0]["model_visible_evidence_ids"]
    for left, right in zip(one[1].serialise(), two[1].serialise(), strict=True):
        left.pop("reasoning_latency_seconds", None)
        right.pop("reasoning_latency_seconds", None)
        assert left == right


def test_retrieval_tool_context_exclusions_are_not_counted_as_acquired():
    state, trace, provider = run(
        [{"summary": "suspicious alpha"}, {"summary": "suspicious beta"}],
        [report("DEFER", aliases=())], max_records=1,
    )
    event = next(event for event in trace.events if event.event == "tool_call")
    assert event.retrieval_returned_count == 2
    assert event.context_excluded_count == 1
    assert event.retrieved_unique_count == 2
    assert event.acquired_unique_count == 1
    assert event.model_visible_unique_count == 1
    assert state.investigation_summary["retrieved_evidence"]["unique_count"] == 2
    assert state.investigation_summary["acquired_evidence"]["unique_count"] == 1
    assert state.investigation_summary["model_visible_evidence"]["unique_count"] == 1
    assert len(provider.requests) == 1


def test_retrieval_and_reasoning_alias_maps_are_round_local():
    first = report("ACQUIRE_INFORMATION", aliases=("E1",), follow_up=("transfer",))
    final = report("ACT", aliases=("E2",))
    state, trace, _ = run([{"summary": "suspicious alpha"}, {"summary": "transfer beta"}], [first, final])
    calls = [event for event in trace.events if event.event == "tool_call"]
    r0 = "fixture.jsonl:r0:summary:snapshot:3"
    r1 = "fixture.jsonl:r1:summary:snapshot:3"
    assert calls[0].retrieval_alias_map == (("E1", r0),)
    assert calls[0].reasoning_alias_map == (("E1", r0),)
    assert calls[1].retrieval_alias_map == (("E1", r1),)
    assert calls[1].reasoning_alias_map == (("E1", r0), ("E2", r1))
    assert [claim.references[0].record_key for claim in state.decision_report.claims] == ["r1"]


def test_single_pass_defer_and_round_limit_are_terminal_and_valid():
    deferred, _, _ = run([{"summary": "suspicious"}], [report("DEFER", aliases=())])
    assert deferred.decision is DecisionAction.DEFER
    assert deferred.decision_reason == "decision_defer"

    acquire_once = report("ACQUIRE_INFORMATION", follow_up=("transfer",))
    limited, _, _ = run([{"summary": "suspicious"}, {"summary": "transfer"}], [acquire_once, report()], max_rounds=1)
    assert limited.decision is DecisionAction.DEFER
    assert limited.decision_reason == "retrieval_limit_reached"
    assert limited.decision_report.decision is DecisionAction.DEFER


def test_no_authorized_documents_and_no_match_are_distinct_terminal_rounds():
    no_auth, auth_trace, _ = run([{"summary": "suspicious hidden"}], [report()], snapshots=[2], allowed=(3,))
    no_match, match_trace, _ = run([{"summary": "ordinary"}], [report()])
    assert no_auth.decision_reason == "no_authorized_evidence"
    assert no_match.decision_reason == "no_matching_evidence"
    assert next(event for event in auth_trace.events if event.event == "tool_call").outcome_code != next(event for event in match_trace.events if event.event == "tool_call").outcome_code


def test_identical_follow_up_query_is_rejected_without_duplicate_tool_call():
    same = report("ACQUIRE_INFORMATION", follow_up=("  SUSPICIOUS   ",))
    state, trace, provider = run([{"summary": "suspicious"}], [same, report()])
    assert state.decision is DecisionAction.DEFER
    assert state.decision_reason == "repeated_query_rejected"
    assert len(provider.requests) == 1
    assert len([event for event in trace.events if event.event == "tool_call"]) == 1


def test_repeated_query_without_candidate_gets_one_fixed_terminal_reasoning_call():
    same = report("ACQUIRE_INFORMATION", aliases=(), follow_up=("  SUSPICIOUS   ",))
    state, trace, provider = run([{"summary": "suspicious"}], [same, report("ACT")],
                                 prompt_variant=INVESTIGATOR_ITERATIVE_PROMPT_VERSION)
    assert state.decision is DecisionAction.ACT
    assert state.decision_reason == "repeated_query_terminal_reasoning"
    assert len(provider.requests) == 2
    model_events = [event for event in trace.events if event.event == "model_call"]
    assert len(model_events) == 2
    assert all(event.calls == 1 for event in model_events)
    assert [event.prompt_version for event in model_events] == [
        "investigator-iterative-v1", "investigator-fixed-v1",
    ]


def test_follow_up_tool_truncation_is_retrieved_but_not_acquired_or_visible():
    first = report("ACQUIRE_INFORMATION", follow_up=("transfer",))
    state, trace, provider = run(
        [
            {"summary": "suspicious first"},
            {"summary": "transfer second"},
            {"summary": "transfer third"},
        ],
        [first, report("ACT", aliases=("E1",))],
        max_records=1,
    )
    second = [event for event in trace.events if event.event == "tool_call"][1]
    assert second.retrieval_returned_count == 2
    assert second.context_excluded_count == 1
    assert second.retrieved_unique_count == 2
    assert second.investigation_retrieved_unique_count == 3
    assert second.acquired_unique_count == 1
    assert second.investigation_acquired_unique_count == 2
    assert second.model_visible_unique_count == 1
    assert second.newly_acquired_evidence_count == 1
    assert state.decision is DecisionAction.ACT
    assert state.investigation_summary["model_visible_evidence"]["unique_count"] == 1
    assert len(provider.requests) == 2
