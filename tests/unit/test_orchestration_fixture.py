"""Engineering-only tests for synthetic orchestration scenarios.

These tests are not genuine-data evaluation and produce no semantic benchmark
scores.  They verify bounded state transitions and provenance safety.
"""

from __future__ import annotations

import pytest

from packages.agent_core.contracts import DecisionAction
from packages.agent_core.fixture_orchestration import (
    DynamicRouterWorkflow,
    FixedPipelineWorkflow,
    SingleAgentWorkflow,
    SyntheticScenario,
    synthetic_reference,
)
from packages.agent_core.orchestration_contracts import SharedResourceBudget
from packages.agent_core.orchestration_langgraph import (
    LangGraphUnavailable,
    langgraph_available,
    run_langgraph_fixture,
)


def scenario(decision: DecisionAction, *, requested: tuple[str, ...] = ()) -> SyntheticScenario:
    case_id = f"synthetic-{decision.value.lower()}"
    return SyntheticScenario(
        case_id,
        "describe observable fixture evidence",
        decision,
        ("fixture observation",),
        (synthetic_reference(case_id, "E1"),),
        requested,
    )


@pytest.mark.parametrize("workflow", [SingleAgentWorkflow, FixedPipelineWorkflow, DynamicRouterWorkflow])
@pytest.mark.parametrize("decision", list(DecisionAction))
def test_fixture_workflows_preserve_decisions(workflow, decision: DecisionAction) -> None:
    requested = ("additional fixture evidence",) if decision is DecisionAction.ACQUIRE_INFORMATION else ()
    result = workflow().run(scenario(decision, requested=requested))
    assert result.failure_code is None
    assert result.report is not None
    assert result.report.decision is decision
    assert result.state.status == "COMPLETED"
    assert result.usage.steps <= result.workflow.startswith("fixed") * 3 + 2


def test_fixed_pipeline_handoffs_and_reproducibility() -> None:
    case = scenario(DecisionAction.ACT)
    first = FixedPipelineWorkflow().run(case)
    second = FixedPipelineWorkflow().run(case)
    assert [(h.source, h.target) for h in first.handoffs] == [
        (h.source, h.target) for h in second.handoffs
    ]
    assert [event.event for event in first.trace] == [event.event for event in second.trace]
    assert len(first.handoffs) == 2


def test_budget_exhaustion_is_fail_closed() -> None:
    result = FixedPipelineWorkflow(SharedResourceBudget(max_steps=1, max_tokens=20)).run(scenario(DecisionAction.ACT))
    assert result.failure_code == "token_budget_exhausted"
    assert result.report is None
    assert result.state.decision is DecisionAction.DEFER


def test_time_budget_exhaustion_is_distinct() -> None:
    result = SingleAgentWorkflow(SharedResourceBudget(max_seconds=0)).run(scenario(DecisionAction.ACT))
    assert result.failure_code == "time_budget_exhausted"
    assert result.report is None


def test_failure_fixture_is_recorded() -> None:
    case = SyntheticScenario(
        "synthetic-provider-failure", "fixture failure", DecisionAction.DEFER, (), (), failure_code="provider_failure"
    )
    result = SingleAgentWorkflow().run(case)
    assert result.failure_code == "provider_failure"
    assert result.report is None


def test_invalid_alias_and_cross_case_provenance_fail_closed() -> None:
    case = SyntheticScenario(
        "synthetic-case-a",
        "fixture provenance",
        DecisionAction.ACT,
        ("observation",),
        (synthetic_reference("synthetic-case-b", "E9"),),
    )
    result = SingleAgentWorkflow().run(case)
    assert result.failure_code == "validation_failed"
    assert result.report is None


def test_router_loop_and_case_state_isolation_are_bounded() -> None:
    loop = SyntheticScenario(
        "synthetic-router-loop", "fixture loop", DecisionAction.DEFER, (), (), failure_code="router_loop"
    )
    result = DynamicRouterWorkflow(SharedResourceBudget(max_steps=4)).run(loop)
    assert result.failure_code == "router_loop"
    first = SingleAgentWorkflow().run(scenario(DecisionAction.ACT))
    second = SingleAgentWorkflow().run(scenario(DecisionAction.DEFER))
    assert first.state.case_id != second.state.case_id
    assert first.state.decision is DecisionAction.ACT
    assert second.state.decision is DecisionAction.DEFER


def test_langgraph_is_optional_and_never_changes_custom_controller() -> None:
    case = scenario(DecisionAction.ACT)
    if not langgraph_available():
        with pytest.raises(LangGraphUnavailable):
            run_langgraph_fixture(case)
        return
    result = run_langgraph_fixture(case)
    assert result.report is not None
    assert result.report.decision is DecisionAction.ACT
