"""Synthetic parity, adversarial and review-ingestion boundary tests."""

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
from packages.agent_core.orchestration_langgraph import (
    LangGraphUnavailable,
    langgraph_available,
    run_langgraph_fixture,
)


def case(decision: DecisionAction = DecisionAction.ACT, failure: str | None = None) -> SyntheticScenario:
    case_id = "synthetic-parity"
    return SyntheticScenario(case_id, "fixture objective", decision, ("observed fact",), (synthetic_reference(case_id, "E1"),), failure_code=failure)


@pytest.mark.parametrize("workflow", ["single_agent", "fixed_pipeline", "dynamic_router"])
def test_langgraph_parity_is_reproducible_or_explicitly_unavailable(workflow: str) -> None:
    if not langgraph_available():
        with pytest.raises(LangGraphUnavailable):
            run_langgraph_fixture(case(), workflow=workflow)
        return
    custom = {"single_agent": SingleAgentWorkflow, "fixed_pipeline": FixedPipelineWorkflow, "dynamic_router": DynamicRouterWorkflow}[workflow]().run(case())
    graph = run_langgraph_fixture(case(), workflow=workflow)
    assert graph.report == custom.report
    assert graph.state.provenance == custom.state.provenance
    assert graph.usage.steps == custom.usage.steps
    assert graph.failure_code == custom.failure_code


@pytest.mark.parametrize(
    "failure",
    ["contradictory_specialists", "router_loop", "unauthorized_handoff", "malformed_provider_output", "report_assembly_failure", "handoff_timeout"],
)
def test_adversarial_orchestration_failures_are_fail_closed(failure: str) -> None:
    result = FixedPipelineWorkflow().run(case(failure=failure))
    assert result.failure_code == failure
    assert result.report is None
