"""End-to-end synthetic BM25 investigation through the existing controller."""

from __future__ import annotations

import json

from packages.agent_core.contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    ResourceBudget,
    ToolContract,
    ToolResult,
)
from packages.agent_core.controller import ExecutionController
from packages.agent_core.evidence_context import build_evidence_context
from packages.agent_core.orchestration import BM25InvestigationStrategy
from packages.agent_core.providers import DeterministicProvider, ProviderResponse
from packages.agent_core.reasoning import EvidenceGroundedReasoner
from packages.agent_core.retrieval_bm25 import BM25EvidenceTool, BM25Retriever
from packages.agent_core.tools import ToolRegistry

CASE = "synthetic-case"
VERSION = "synthetic-v1"
QUERY = "suspicious transfer"


def ref(key: str, *, snapshot: int = 3) -> EvidenceReference:
    return EvidenceReference("fixture.jsonl", key, "summary", VERSION, snapshot, lineage=(f"lineage-{key}",))


def response(decision: str = "ACT") -> dict[str, object]:
    return {
        "decision": decision,
        "claims": ([{"text": "A synthetic record matches the query.", "evidence_aliases": ["E1"]}] if decision == "ACT" else []),
        "explanation": "synthetic fixture result",
        "requested_evidence": [],
        "escalation_reason": "",
        "uncertainty": {},
    }


def setup(records, *, snapshots=None, allowed=(3,), top_k=10, max_records=64, max_bytes=12_000,
          decision="ACT", budget=None, active_case=CASE, tool_case=CASE, dataset=VERSION, payload=None, query=QUERY):
    snapshots = snapshots or [3] * len(records)
    refs = tuple(ref(f"record-{i}", snapshot=snapshot) for i, snapshot in enumerate(snapshots))
    index = BM25Retriever(refs, records, dataset_version=VERSION, snapshot=3)
    tool = BM25EvidenceTool(index, case_id=tool_case, max_top_k=top_k, max_context_records=max_records, max_context_bytes=max_bytes)
    registry = ToolRegistry()
    registry.register(tool)
    provider = DeterministicProvider(payload or response(decision))
    strategy = BM25InvestigationStrategy(tool.contract.name, tool_case, query, EvidenceGroundedReasoner(provider), top_k=top_k)
    state = AgentState(
        "investigate synthetic suspicious transfer",
        ExecutionContext(active_case, dataset, 3, tuple(allowed)),
        BudgetLedger(budget or ResourceBudget()),
    )
    trace = ExecutionController(registry).run(state, strategy)
    return state, trace, provider


def test_success_runs_retrieval_context_reasoning_and_decision_with_readable_trace():
    state, trace, provider = setup([{"summary": "suspicious transfer evidence"}])
    assert state.decision is DecisionAction.ACT
    assert state.evidence == [ref("record-0")]
    request = provider.requests[0]
    prompt = request.context["messages"][1]["content"]
    assert "suspicious transfer evidence" in prompt
    event = next(row for row in trace.events if row.event == "tool_call")
    assert (event.query, event.evidence_ids) == (QUERY, ("E1",))
    assert event.canonical_evidence_ids == ("fixture.jsonl:record-0:summary:snapshot:3",)
    assert (event.retrieval_total_matches, event.retrieval_returned_count, event.retrieval_excluded_by_top_k) == (1, 1, 0)
    assert event.budget_tool_calls_used == 1
    assert "suspicious transfer evidence" in json.dumps(trace.serialise())


def test_empty_query_no_match_and_no_authorized_evidence_have_distinct_outcomes():
    no_match, no_match_trace, no_match_provider = setup([{"summary": "ordinary market activity"}], decision="DEFER")
    unauthorized, unauthorized_trace, unauthorized_provider = setup(
        [{"summary": "suspicious transfer private snapshot"}], snapshots=[2], allowed=(3,), decision="DEFER"
    )
    _, empty_trace, empty_provider = setup([{"summary": "ordinary market activity"}], decision="DEFER", query="   ")
    assert no_match.decision is unauthorized.decision is DecisionAction.DEFER
    assert no_match_provider.requests == unauthorized_provider.requests == empty_provider.requests == []
    assert next(e for e in no_match_trace.events if e.event == "tool_call").outcome_code == "no_matching_evidence"
    unauthorized_event = next(e for e in unauthorized_trace.events if e.event == "tool_call")
    assert unauthorized_event.outcome_code == "no_authorized_evidence"
    assert unauthorized_event.authorized_document_count == 0
    assert "private snapshot" not in json.dumps(unauthorized_trace.serialise())
    assert next(e for e in empty_trace.events if e.event == "tool_call").outcome_code == "empty_query"
    assert (next(e for e in empty_trace.events if e.event == "tool_call").query_term_count) == 0


def test_case_mismatch_fails_closed_before_reasoning():
    state, trace, provider = setup([{"summary": "suspicious transfer"}], active_case="other-case")
    assert state.decision is DecisionAction.ESCALATE
    assert provider.requests == []
    event = next(row for row in trace.events if row.event == "tool_call")
    assert event.failure_code == "case_mismatch"
    assert event.evidence_count == 0


def test_exhausted_tool_budget_is_traced_without_invoking_acquisition():
    state, trace, provider = setup(
        [{"summary": "suspicious transfer"}], budget=ResourceBudget(max_tool_calls=0)
    )
    assert state.decision is DecisionAction.DEFER
    assert provider.requests == []
    event = next(row for row in trace.events if row.event == "budget_exhausted")
    assert event.query == QUERY
    assert (event.budget_tool_calls_used, event.budget_tool_calls_limit) == (0, 0)


def test_top_k_and_context_byte_cutoffs_are_separately_accounted():
    records = [
        {"summary": "suspicious transfer strong match"},
        {"summary": "suspicious transfer " + "padding " * 100},
        {"summary": "suspicious transfer weaker match"},
    ]
    # Rank the short, repeated-term record first and size the context to exactly that row.
    refs = (ref("record-0"), ref("record-1"), ref("record-2"))
    index = BM25Retriever(refs, records, dataset_version=VERSION, snapshot=3)
    one = index.search(QUERY, top_k=1).results[0]
    exact_one_context = build_evidence_context((one.reference,), (one.record,), snapshot=3, dataset_version=VERSION, tool_calls=1)
    state, trace, provider = setup(
        records,
        top_k=3,
        max_records=3,
        max_bytes=exact_one_context.context_bytes,
        decision="DEFER",
    )
    event = next(row for row in trace.events if row.event == "tool_call")
    assert event.retrieval_total_matches == 3
    assert event.retrieval_returned_count == 3
    assert event.retrieval_excluded_by_top_k == 0
    assert event.context_excluded_count == 2
    assert event.context_truncated is True
    assert "padding" not in provider.requests[0].context["messages"][1]["content"]

    top_state, top_trace, _ = setup(records, top_k=1, decision="DEFER")
    top_event = next(row for row in top_trace.events if row.event == "tool_call")
    assert top_state.decision is DecisionAction.DEFER
    assert (top_event.retrieval_total_matches, top_event.retrieval_returned_count, top_event.retrieval_excluded_by_top_k) == (3, 1, 2)


def test_repeat_investigation_produces_identical_decision_evidence_and_trace():
    first = setup([{"summary": "suspicious transfer"}])
    second = setup([{"summary": "suspicious transfer"}])
    assert first[0].decision == second[0].decision
    assert first[0].evidence == second[0].evidence
    for left, right in zip(first[1].serialise(), second[1].serialise(), strict=True):
        left.pop("reasoning_latency_seconds", None)
        right.pop("reasoning_latency_seconds", None)
        assert left == right


def test_reasoning_failure_terminates_once_with_stable_reason_code():
    class BrokenProvider:
        def generate(self, request):
            raise ValueError("fixture provider failure")

    index = BM25Retriever((ref("one"),), ({"summary": "suspicious transfer"},), dataset_version=VERSION, snapshot=3)
    registry = ToolRegistry()
    registry.register(BM25EvidenceTool(index, case_id=CASE))
    state = AgentState("test failure", ExecutionContext(CASE, VERSION, 3, (3,)), BudgetLedger(ResourceBudget(max_iterations=6)))
    trace = ExecutionController(registry).run(
        state, BM25InvestigationStrategy("bm25_evidence", CASE, QUERY, EvidenceGroundedReasoner(BrokenProvider()))
    )
    decisions = [event for event in trace.events if event.event == "decision"]
    assert len(decisions) == 1
    assert decisions[0].reason_code == "reasoning_failure"
    assert state.decision_reason == "reasoning_failure"
    assert not any(event.event == "terminal_override" for event in trace.events)


def test_invalid_reasoning_context_is_terminal_defer():
    class InvalidContextTool:
        contract = ToolContract("invalid_context_fixture", "fixture", ("read_only",), (), ())
        def invoke(self, arguments, context):
            return ToolResult(self.contract.name, {"query": QUERY, "retrieval_metadata": {"outcome_code": "complete"}})

    registry = ToolRegistry()
    registry.register(InvalidContextTool())
    provider = DeterministicProvider(response())
    state = AgentState("invalid context", ExecutionContext(CASE, VERSION, 3, (3,)), BudgetLedger(ResourceBudget(max_iterations=6)))
    trace = ExecutionController(registry).run(state, BM25InvestigationStrategy("invalid_context_fixture", CASE, QUERY, EvidenceGroundedReasoner(provider)))
    decisions = [event for event in trace.events if event.event == "decision"]
    assert len(decisions) == 1
    assert state.decision is DecisionAction.DEFER
    assert decisions[0].reason_code == "invalid_retrieval_context"
    assert provider.requests == []


def test_claim_preserves_only_its_resolved_citation_when_two_records_are_retrieved():
    claim_response = response()
    claim_response["claims"] = [{"text": "One record supports this claim.", "evidence_aliases": ["E2"]}]
    state, trace, _ = setup([
        {"summary": "suspicious transfer first"},
        {"summary": "suspicious transfer second"},
    ], payload=claim_response)
    assert len(state.evidence) == 2
    assert state.decision_report is not None
    claim = state.decision_report.claims[0]
    assert [ref.record_key for ref in claim.references] == ["record-1"]
    final = next(event for event in trace.events if event.event == "decision")
    assert final.claim_evidence_ids == (("fixture.jsonl:record-1:summary:snapshot:3",),)


def test_reasoning_budget_exhaustion_and_unknown_fixture_usage_are_explicit():
    exhausted, exhausted_trace, exhausted_provider = setup(
        [{"summary": "suspicious transfer"}], budget=ResourceBudget(max_tokens=0)
    )
    assert exhausted.decision is DecisionAction.DEFER
    assert exhausted.decision_reason == "reasoning_token_budget_exhausted"
    assert exhausted_provider.requests == []
    assert next(e for e in exhausted_trace.events if e.event == "decision").reason_code == "reasoning_token_budget_exhausted"

    state, trace, _ = setup([{"summary": "suspicious transfer"}])
    assert state.reasoning_token_usage is None
    assert state.reasoning_token_usage_known is False
    assert next(e for e in trace.events if e.event == "decision").reasoning_token_usage_known is False


def test_provider_reported_reasoning_tokens_are_accounted_without_inventing_fixture_usage():
    class CountingProvider:
        def generate(self, request):
            return ProviderResponse(
                "counting-fixture", response(), "stop", tokens=7,
                metadata={"prompt_eval_count": "4", "eval_count": "3"},
            )

    index = BM25Retriever((ref("one"),), ({"summary": "suspicious transfer"},), dataset_version=VERSION, snapshot=3)
    registry = ToolRegistry()
    registry.register(BM25EvidenceTool(index, case_id=CASE))
    state = AgentState("count tokens", ExecutionContext(CASE, VERSION, 3, (3,)), BudgetLedger(ResourceBudget(max_tokens=2000)))
    trace = ExecutionController(registry).run(
        state, BM25InvestigationStrategy("bm25_evidence", CASE, QUERY, EvidenceGroundedReasoner(CountingProvider()))
    )
    assert state.budget.tokens == 7
    assert state.reasoning_token_usage == 7
    assert state.reasoning_token_usage_known is True
    assert next(event for event in trace.events if event.event == "decision").reason_code == "decision_act"


def test_iteration_boundary_preserves_terminal_answer():
    state, trace, _ = setup(
        [{"summary": "suspicious transfer"}], budget=ResourceBudget(max_iterations=1)
    )
    terminal = next(event for event in trace.events if event.event == "decision")
    assert terminal.decision == state.decision.value == "ACT"
    assert state.decision_reason == "decision_act"


def test_oversized_single_record_is_excluded_without_reasoner_call():
    empty_context = build_evidence_context((), (), snapshot=3, dataset_version=VERSION, tool_calls=1)
    state, trace, provider = setup(
        [{"summary": "suspicious transfer " + "large " * 200}],
        max_bytes=empty_context.context_bytes,
        decision="DEFER",
    )
    event = next(event for event in trace.events if event.event == "tool_call")
    assert event.outcome_code == "context_limit_excluded_all"
    assert event.retrieval_returned_count == 1
    assert event.context_excluded_count == 1
    assert provider.requests == []
    assert state.decision_reason == "context_limit_excluded_all"


def test_dataset_mismatch_is_visible_through_controller():
    state, trace, provider = setup([{"summary": "suspicious transfer"}], dataset="wrong-version")
    event = next(event for event in trace.events if event.event == "tool_call")
    assert event.failure_code == "dataset_mismatch"
    assert state.decision_reason == "dataset_mismatch"
    assert provider.requests == []
