"""Deterministic synthetic orchestration workflows used for engineering tests.

No genuine dataset is imported here.  The scenarios are test fixtures only and
must never be reported as investigation or model-performance results.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

from .contracts import DecisionAction, EvidenceReference
from .orchestration_contracts import (
    AgentHandoff,
    BudgetUsage,
    DecisionValidator,
    FinalReportAssembler,
    InvestigationState,
    OrchestrationResult,
    SharedResourceBudget,
    SpecialistInput,
    SpecialistOutput,
    SpecialistRole,
    TraceEvent,
)
from .validation import DecisionReport, EvidenceValidator, ValidatedClaim


@dataclass(frozen=True)
class SyntheticScenario:
    """Clearly synthetic, deterministic evidence fixture."""

    scenario_id: str
    objective: str
    decision: DecisionAction
    observations: tuple[str, ...]
    references: tuple[EvidenceReference, ...]
    requested_evidence: tuple[str, ...] = ()
    rationale: str = "synthetic fixture rationale"
    failure_code: str | None = None


def synthetic_reference(scenario_id: str, alias: str) -> EvidenceReference:
    return EvidenceReference("synthetic_fixture", f"{scenario_id}:{alias}", "fact", "synthetic-v1", 1)


class FixtureAgent:
    def __init__(self, role: SpecialistRole, scenario: SyntheticScenario) -> None:
        self.role = role
        self.scenario = scenario

    def act(self, request: SpecialistInput) -> SpecialistOutput:
        if self.scenario.failure_code and self.role is SpecialistRole.FINAL_DECISION:
            return SpecialistOutput(self.role, failure_code=self.scenario.failure_code)
        return SpecialistOutput(
            role=self.role,
            observations=self.scenario.observations,
            interpretations=() if self.role is SpecialistRole.EVIDENCE_ANALYST else (self.scenario.rationale,),
            claims=self.scenario.observations if self.role is SpecialistRole.FINAL_DECISION else (),
            references=self.scenario.references,
            decision=self.scenario.decision if self.role is SpecialistRole.FINAL_DECISION else None,
            rationale=self.scenario.rationale,
            requested_evidence=self.scenario.requested_evidence,
            token_usage=20,
        )


class FixtureDecisionValidator:
    def __init__(self) -> None:
        self._validator = EvidenceValidator()

    def validate(self, report: DecisionReport, state: InvestigationState) -> DecisionReport:
        if any(
            reference.source != "synthetic_fixture"
            or not reference.record_key.startswith(f"{state.case_id}:")
            for claim in report.claims
            for reference in claim.references
        ):
            raise ValueError("cross-case or non-fixture evidence reference")
        return self._validator.validate_decision_report(report)


class FixtureReportAssembler:
    def assemble(self, state: InvestigationState) -> DecisionReport:
        claims = tuple(
            ValidatedClaim(text=text, references=state.provenance,
                           citation_ids_valid=bool(state.provenance),
                           citations_visible=bool(state.provenance),
                           model_reported_support=bool(state.provenance))
            for text in state.observations
        )
        return DecisionReport(
            decision=state.decision or DecisionAction.DEFER,
            claims=claims if state.decision is DecisionAction.ACT else (),
            explanation=state.rationale,
            requested_evidence=tuple(state.uncertainty) if state.decision is DecisionAction.ACQUIRE_INFORMATION else (),
            escalation_reason=state.rationale if state.decision is DecisionAction.ESCALATE else "",
        )


class FixtureWorkflow:
    def __init__(self, budget: SharedResourceBudget | None = None) -> None:
        self.budget = budget or SharedResourceBudget()
        self.validator: DecisionValidator = FixtureDecisionValidator()
        self.assembler: FinalReportAssembler = FixtureReportAssembler()

    def _run(self, name: str, scenario: SyntheticScenario, roles: tuple[SpecialistRole, ...]) -> OrchestrationResult:
        started = monotonic()
        usage = BudgetUsage()
        trace: list[TraceEvent] = []
        handoffs: list[AgentHandoff] = []
        state = InvestigationState(scenario.scenario_id, scenario.objective, observations=scenario.observations, provenance=scenario.references, decision=scenario.decision, rationale=scenario.rationale, uncertainty=scenario.requested_evidence, phase="reasoning", status="RUNNING")
        outputs: list[SpecialistOutput] = []
        for index, role in enumerate(roles, 1):
            usage.elapsed_seconds = monotonic() - started
            if not usage.can_consume(self.budget, tokens=20):
                failure = "time_budget_exhausted" if usage.elapsed_seconds > self.budget.max_seconds else "token_budget_exhausted"
                return OrchestrationResult(name, state.with_update(status="DEFERRED", decision=DecisionAction.DEFER, rationale=failure), None, tuple(trace + [TraceEvent(index, "budget_exhausted", role.value, failure)]), tuple(handoffs), usage, failure)
            usage.steps += 1
            usage.tokens += 20
            output = FixtureAgent(role, scenario).act(SpecialistInput(role, state, tuple(outputs), self.budget.max_steps - usage.steps, self.budget.max_tokens - usage.tokens))
            outputs.append(output)
            trace.append(TraceEvent(index, "specialist_output", role.value, output.failure_code or "ok", output.decision.value if output.decision else None, output.failure_code is None))
            if output.failure_code:
                return OrchestrationResult(name, state.with_update(status="FAILED"), None, tuple(trace), tuple(handoffs), usage, output.failure_code)
            if index < len(roles):
                usage.handoffs += 1
                handoffs.append(AgentHandoff(role, roles[index], index, "authorised fixture handoff"))
                trace.append(TraceEvent(index, "handoff", role.value, roles[index].value, success=True))
        usage.elapsed_seconds = monotonic() - started
        try:
            report = self.validator.validate(self.assembler.assemble(state), state)
        except ValueError as exc:
            trace.append(TraceEvent(len(trace) + 1, "validation_failed", name, str(exc), success=False))
            return OrchestrationResult(name, state.with_update(status="FAILED"), None, tuple(trace), tuple(handoffs), usage, "validation_failed")
        trace.append(TraceEvent(len(trace) + 1, "completed", name, report.decision.value, report.decision.value, True))
        return OrchestrationResult(name, state.with_update(status="COMPLETED"), report, tuple(trace), tuple(handoffs), usage)


class SingleAgentWorkflow(FixtureWorkflow):
    def run(self, scenario: SyntheticScenario) -> OrchestrationResult:
        return self._run("single_agent_fixture", scenario, (SpecialistRole.FINAL_DECISION,))


class FixedPipelineWorkflow(FixtureWorkflow):
    def run(self, scenario: SyntheticScenario) -> OrchestrationResult:
        return self._run("fixed_pipeline_fixture", scenario, (SpecialistRole.EVIDENCE_ANALYST, SpecialistRole.SKEPTICAL_REVIEWER, SpecialistRole.FINAL_DECISION))


class DynamicRouterWorkflow(FixtureWorkflow):
    def run(self, scenario: SyntheticScenario) -> OrchestrationResult:
        # Deterministic fixture router: missing evidence is routed to the analyst first.
        roles = (SpecialistRole.EVIDENCE_ANALYST, SpecialistRole.FINAL_DECISION) if scenario.requested_evidence else (SpecialistRole.SKEPTICAL_REVIEWER, SpecialistRole.FINAL_DECISION)
        return self._run("dynamic_router_fixture", scenario, roles)
