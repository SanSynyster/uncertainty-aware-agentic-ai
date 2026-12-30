"""Optional LangGraph implementation of the fixture workflow state machine.

LangGraph is deliberately optional for the core package.  Importing this module
never changes the custom controller; callers receive a clear error if the
optional dependency is not installed.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .fixture_orchestration import FixtureWorkflow, SyntheticScenario
from .orchestration_contracts import OrchestrationResult, SharedResourceBudget

try:  # pragma: no cover - availability is environment-dependent
    _graph = import_module("langgraph.graph")
    END: Any = _graph.END
    START: Any = _graph.START
    StateGraph: Any = _graph.StateGraph
except ImportError:  # pragma: no cover
    END = START = StateGraph = None


class LangGraphUnavailable(RuntimeError):
    pass


def langgraph_available() -> bool:
    return StateGraph is not None


def run_langgraph_fixture(
    scenario: SyntheticScenario,
    *,
    workflow: str = "single_agent",
    budget: SharedResourceBudget | None = None,
) -> OrchestrationResult:
    """Run the same bounded fixture semantics through LangGraph when installed."""
    if StateGraph is None:
        raise LangGraphUnavailable("Install the optional 'langgraph' dependency to run this adapter")
    # Keep graph state private and normalize the result to the provider-neutral contract.
    fixture_workflow = FixtureWorkflow(budget)
    roles = {
        "single_agent": (workflow_role(scenario),),
        "fixed_pipeline": (
            _role("evidence_analyst"),
            _role("skeptical_reviewer"),
            _role("final_decision"),
        ),
        "dynamic_router": (
            (_role("evidence_analyst"), _role("final_decision"))
            if scenario.requested_evidence
            else (_role("skeptical_reviewer"), _role("final_decision"))
        ),
    }
    if workflow not in roles:
        raise ValueError(f"unknown fixture workflow: {workflow}")
    graph = StateGraph(dict[str, Any])
    graph.add_node("run", lambda state: {"result": fixture_workflow._run("langgraph_fixture", scenario, roles[workflow])})
    graph.add_edge(START, "run")
    graph.add_edge("run", END)
    output = graph.compile().invoke({})
    return output["result"]


def workflow_role(scenario: SyntheticScenario):
    return _role("final_decision")


def _role(value: str):
    from .orchestration_contracts import SpecialistRole

    return SpecialistRole(value)
