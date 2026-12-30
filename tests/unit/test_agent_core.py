"""Synthetic software fixtures for core contracts; no genuine dataset rows."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from packages.agent_core.citations import EvidenceAliasMap
from packages.agent_core.contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    PlannedAction,
    ResourceBudget,
    ToolContract,
    ToolFailure,
    ToolResult,
)
from packages.agent_core.controller import ExecutionController, Strategy
from packages.agent_core.decision_policy import ConservativePolicy
from packages.agent_core.evaluation import (
    CostMatrix,
    FailureSeverity,
    InvestigationEvaluation,
    aggregate_investigations,
)
from packages.agent_core.evidence_projection import project_records, projection_hash
from packages.agent_core.orchestration import (
    DynamicRouterStrategy,
    FixedPipelineStrategy,
    SingleAgentStrategy,
)
from packages.agent_core.providers import DeterministicProvider, ProviderRequest
from packages.agent_core.tools import ToolRegistry
from packages.agent_core.validation import (
    AgentReport,
    DecisionReport,
    EvidenceValidator,
    SemanticSupport,
    ValidatedClaim,
)


@dataclass
class FakeEvidenceTool:
    contract = ToolContract(
        name="fake_evidence",
        description="Synthetic unit-test evidence only.",
        capabilities=("read_only", "single_snapshot"),
        input_fields=("tx_id",),
        output_fields=("value",),
    )

    def invoke(self, arguments: dict[str, object], context: ExecutionContext) -> ToolResult:
        ref = EvidenceReference(
            "fixture", str(arguments["tx_id"]), "value", context.dataset_version
        )
        return ToolResult(self.contract.name, {"value": "observed"}, evidence=(ref,))


@dataclass
class RetryOnceTool:
    contract = ToolContract(
        name="retry_once",
        description="Synthetic retryable failure fixture.",
        capabilities=("read_only",),
        input_fields=(),
        output_fields=("value",),
    )
    attempts: int = 0

    def invoke(self, arguments: dict[str, object], context: ExecutionContext) -> ToolResult:
        self.attempts += 1
        if self.attempts == 1:
            return ToolResult(
                self.contract.name,
                {},
                failure=ToolFailure("temporary", "retry me", retryable=True),
            )
        return ToolResult(self.contract.name, {"value": "recovered"})


def make_state(budget: ResourceBudget | None = None) -> AgentState:
    return AgentState(
        objective="inspect synthetic fixture evidence",
        context=ExecutionContext("case-1", "fixture-v1", 1, (1,)),
        budget=BudgetLedger(budget or ResourceBudget()),
    )


def run(strategy: Strategy, state: AgentState | None = None):
    registry = ToolRegistry()
    registry.register(FakeEvidenceTool())
    return ExecutionController(registry).run(state or make_state(), strategy)


def test_three_strategies_share_bounded_controller_and_trace() -> None:
    strategies: list[Strategy] = [
        SingleAgentStrategy("fake_evidence", 7),
        FixedPipelineStrategy("fake_evidence", 7),
        DynamicRouterStrategy("fake_evidence", 7, "graph evidence"),
    ]
    for strategy in strategies:
        state = make_state()
        trace = run(strategy, state)
        assert state.decision is DecisionAction.ACT
        assert state.status.value == "ACTED"
        assert state.evidence
        assert trace.events
        assert all(event.event in {"tool_call", "decision"} for event in trace.events)


def test_fixed_pipeline_records_handoffs() -> None:
    state = make_state()
    run(FixedPipelineStrategy("fake_evidence", 7), state)
    assert state.handoffs == [
        "planner->evidence_investigator",
        "evidence_investigator->verifier",
        "verifier->report_generator",
    ]


def test_iteration_budget_forces_defer() -> None:
    state = make_state(ResourceBudget(max_iterations=1, max_tool_calls=4))
    run(SingleAgentStrategy("fake_evidence", 7), state)
    assert state.decision is DecisionAction.DEFER
    assert state.decision_reason == "iteration_budget_exhausted"


def test_phase_budget_reserves_reporting_time() -> None:
    state = make_state(
        ResourceBudget(max_iterations=3, max_seconds=30, reporting_reserve_seconds=30)
    )
    trace = run(SingleAgentStrategy("fake_evidence", 7), state)
    assert state.decision is DecisionAction.DEFER
    assert state.decision_reason == "acquisition_phase_budget_exhausted"
    assert trace.events[-1].event == "phase_budget_exhausted"


def test_acquire_information_returns_to_tool_phase() -> None:
    class RequestMore:
        name = "request-more"
        request_acquisition = False
        step = 0

        def next_action(self, state: AgentState) -> PlannedAction:
            if not state.evidence:
                return PlannedAction("initial evidence", "fake_evidence", {"tx_id": 7})
            if self.request_acquisition:
                self.request_acquisition = False
                return PlannedAction("additional evidence", "fake_evidence", {"tx_id": 8})
            if self.step == 0:
                self.step += 1
                self.request_acquisition = True
                return PlannedAction(
                    "request additional evidence",
                    decision=DecisionAction.ACQUIRE_INFORMATION,
                )
            return PlannedAction("final supported finding", decision=DecisionAction.ACT)

        def observe(self, state: AgentState, result: ToolResult) -> None:
            self.request_acquisition = False

    state = make_state(ResourceBudget(max_iterations=5, max_tool_calls=4))
    trace = run(RequestMore(), state)
    assert state.decision is DecisionAction.ACT
    assert sum(event.event == "tool_call" for event in trace.events) == 2


def test_projection_preserves_records_and_is_deterministic() -> None:
    records = ({"record_key": "a", "value": -1}, {"record_key": "b", "value": 2})
    result = project_records(records)
    assert result.input_records == result.output_records == 2
    assert tuple(result.payload) == (
        {"record_key": "a", "value": -1},
        {"record_key": "b", "value": 2},
    )
    assert projection_hash(result) == projection_hash(project_records(records))


def test_case_local_aliases_resolve_and_reject_unknown_values() -> None:
    refs = (
        EvidenceReference("fixture", "a", "edge", "fixture-v1", 1),
        EvidenceReference("fixture", "b", "edge", "fixture-v1", 1),
    )
    aliases = EvidenceAliasMap.from_references(refs)
    assert aliases.canonical("E1") == "fixture:a:edge:snapshot:1"
    assert aliases.resolve("E2") == refs[1]
    with pytest.raises(ValueError, match="Unknown evidence alias"):
        aliases.resolve("E9")


def test_alias_validator_reconstructs_canonical_provenance_and_fails_closed() -> None:
    first = EvidenceReference("fixture", "a", "edge", "fixture-v1", 1)
    second = EvidenceReference("fixture", "b", "edge", "fixture-v1", 1)
    aliases = EvidenceAliasMap.from_references((first, second))
    claim = EvidenceValidator().validate_alias_claim("linked", aliases, ("E1", "E2"))
    assert claim.supported is None
    assert claim.semantic_support is SemanticSupport.NOT_ASSESSED
    assert claim.references == (first, second)
    with pytest.raises(ValueError, match="Unknown evidence alias"):
        EvidenceValidator().validate_alias_claim("invalid", aliases, ("E99",))


def test_decision_specific_reports_fail_closed() -> None:
    validator = EvidenceValidator()
    supported = ValidatedClaim(
        "observed", (EvidenceReference("fixture", "a", "value", "v1", 1),),
        citation_ids_valid=True, citations_visible=True,
        semantic_support=SemanticSupport.SUPPORTED,
    )
    assert validator.validate_decision_report(
        DecisionReport(DecisionAction.ACT, (supported,))
    ).claims
    assert validator.validate_decision_report(DecisionReport(DecisionAction.DEFER)).claims == ()
    assert validator.validate_decision_report(DecisionReport(DecisionAction.DEFER, (supported,)))
    assert validator.validate_decision_report(
        DecisionReport(DecisionAction.ACQUIRE_INFORMATION, requested_evidence=("edge history",))
    )
    assert validator.validate_decision_report(
        DecisionReport(DecisionAction.ESCALATE, escalation_reason="tool failure")
    )
    with pytest.raises(ValueError, match="ACT requires"):
        validator.validate_decision_report(DecisionReport(DecisionAction.ACT))
    with pytest.raises(ValueError, match="DEFER factual"):
        validator.validate_decision_report(
            DecisionReport(DecisionAction.DEFER, (ValidatedClaim("placeholder", (), False),))
        )
    with pytest.raises(ValueError, match="ACQUIRE_INFORMATION"):
        validator.validate_decision_report(DecisionReport(DecisionAction.ACQUIRE_INFORMATION))
    with pytest.raises(ValueError, match="ESCALATE"):
        validator.validate_decision_report(DecisionReport(DecisionAction.ESCALATE))


def test_tool_budget_and_unknown_tool_are_explicit() -> None:
    state = make_state(ResourceBudget(max_iterations=3, max_tool_calls=0))
    trace = run(SingleAgentStrategy("fake_evidence", 7), state)
    assert state.decision is DecisionAction.DEFER
    assert trace.events[-1].event == "budget_exhausted"

    registry = ToolRegistry()
    result = registry.invoke("missing", {}, state.context)
    assert result.failure == ToolFailure("unknown_tool", "Tool is not allowlisted", False)


def test_label_capability_is_rejected() -> None:
    registry = ToolRegistry()
    registry.register(FakeEvidenceTool())
    state = make_state()
    state.context = ExecutionContext("case-1", "fixture-v1", 1, (1,), labels_allowed=True)
    result = registry.invoke("fake_evidence", {"tx_id": 7}, state.context)
    assert result.failure is not None
    assert result.failure.code == "invalid_context"


def test_repeat_tool_action_fails_closed() -> None:
    class Repeater:
        name = "repeater"

        def next_action(self, state: AgentState) -> PlannedAction:
            return PlannedAction("repeat", "fake_evidence", {"tx_id": 7})

        def observe(self, state: AgentState, result: ToolResult) -> None:
            pass

    state = make_state()
    trace = run(Repeater(), state)
    assert state.status.value == "FAILED"
    assert trace.events[-1].event == "repeat_detected"


def test_provider_policy_and_report_validation_are_explicit() -> None:
    provider = DeterministicProvider({"decision": "DEFER"})
    response = provider.generate(ProviderRequest("system", "objective", {}, "Decision", 100))
    assert response.model_id == "deterministic-fixture"
    assert response.structured["decision"] == "DEFER"
    assert len(provider.requests) == 1

    state = make_state()
    assert ConservativePolicy().decide(state).action is DecisionAction.ACQUIRE_INFORMATION
    reference = EvidenceReference("fixture", "7", "value", "fixture-v1")
    claim = EvidenceValidator().validate_claim("observed", (reference,))
    report = AgentReport("observed", (claim,), DecisionAction.ACT, (), (("confidence", "unknown"),))
    assert EvidenceValidator().validate_report(report) == report


def test_retryable_failure_is_bounded_and_recovered() -> None:
    tool = RetryOnceTool()
    registry = ToolRegistry()
    registry.register(tool)

    class RetryStrategy:
        name = "retry_strategy"

        def next_action(self, state: AgentState) -> PlannedAction:
            if state.observations:
                return PlannedAction("finish", decision=DecisionAction.ACT)
            return PlannedAction("retryable operation", "retry_once")

        def observe(self, state: AgentState, result: ToolResult) -> None:
            pass

    state = make_state(ResourceBudget(max_iterations=5, max_retries=1))
    trace = ExecutionController(registry).run(state, RetryStrategy())
    assert state.decision is DecisionAction.ACT
    assert tool.attempts == 2
    assert any(event.event == "retry_scheduled" for event in trace.events)


def test_investigation_metrics_and_cost_matrix_keep_dimensions_separate() -> None:
    evaluation = InvestigationEvaluation(
        "fixture-case",
        frozenset({"a", "b"}),
        frozenset({"a", "noise"}),
        supported_claims=2,
        unsupported_claims=1,
        unverifiable_claims=1,
        valid_tool_calls=2,
        attempted_tool_calls=3,
        terminated=True,
        decision=DecisionAction.DEFER,
        iterations=3,
        handoffs=1,
        retries=1,
        tokens=10,
        estimated_cost=0.02,
        latency_seconds=0.1,
        failure_severities=(FailureSeverity.MINOR,),
    )
    metrics = evaluation.metrics()
    assert metrics["evidence_completeness"] == 0.5
    assert metrics["supported_claim_rate"] == 0.5
    assert metrics["tool_validity"] == 2 / 3
    assert CostMatrix().loss(DecisionAction.ACT, "illicit") == 0.0
    assert CostMatrix().loss(DecisionAction.ACT, None) is None
    aggregate = aggregate_investigations([evaluation])
    assert aggregate["decision_counts"]["DEFER"] == 1  # type: ignore[index]
