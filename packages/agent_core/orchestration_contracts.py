"""Provider- and domain-independent contracts for bounded orchestration.

These contracts are intentionally small.  Financial-crime adapters may populate
the evidence context, but orchestration never depends on their schemas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from .contracts import DecisionAction, EvidenceReference
from .evidence_context import EvidenceContext
from .validation import DecisionReport


class SpecialistRole(StrEnum):
    EVIDENCE_ANALYST = "evidence_analyst"
    SKEPTICAL_REVIEWER = "skeptical_reviewer"
    FINAL_DECISION = "final_decision"
    ROUTER = "router"


@dataclass(frozen=True)
class SharedResourceBudget:
    """Immutable limits used by every workflow and incremented by the runner."""

    max_steps: int = 8
    max_handoffs: int = 8
    max_tokens: int = 2_000
    max_seconds: float = 30.0


@dataclass
class BudgetUsage:
    steps: int = 0
    handoffs: int = 0
    tokens: int = 0
    elapsed_seconds: float = 0.0

    def can_consume(self, budget: SharedResourceBudget, *, tokens: int = 0) -> bool:
        return (
            self.steps < budget.max_steps
            and self.handoffs <= budget.max_handoffs
            and self.tokens + tokens <= budget.max_tokens
            and self.elapsed_seconds <= budget.max_seconds
        )


@dataclass(frozen=True)
class InvestigationState:
    case_id: str
    objective: str
    evidence: EvidenceContext | None = None
    observations: tuple[str, ...] = ()
    interpretations: tuple[str, ...] = ()
    decision: DecisionAction | None = None
    rationale: str = ""
    uncertainty: tuple[str, ...] = ()
    phase: str = "ready"
    status: str = "READY"
    provenance: tuple[EvidenceReference, ...] = ()

    def with_update(self, **changes: Any) -> "InvestigationState":
        values = self.__dict__.copy()
        values.update(changes)
        return InvestigationState(**values)


@dataclass(frozen=True)
class SpecialistInput:
    role: SpecialistRole
    state: InvestigationState
    prior_outputs: tuple["SpecialistOutput", ...] = ()
    remaining_steps: int = 0
    remaining_tokens: int = 0


@dataclass(frozen=True)
class SpecialistOutput:
    role: SpecialistRole
    observations: tuple[str, ...] = ()
    interpretations: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()
    references: tuple[EvidenceReference, ...] = ()
    decision: DecisionAction | None = None
    rationale: str = ""
    requested_evidence: tuple[str, ...] = ()
    failure_code: str | None = None
    token_usage: int = 0


@dataclass(frozen=True)
class AgentHandoff:
    source: SpecialistRole
    target: SpecialistRole
    sequence: int
    reason: str
    permitted_fields: tuple[str, ...] = ("evidence", "observations", "interpretations", "uncertainty")


@dataclass(frozen=True)
class TraceEvent:
    sequence: int
    event: str
    actor: str
    detail: str = ""
    decision: str | None = None
    success: bool | None = None


@dataclass(frozen=True)
class OrchestrationResult:
    workflow: str
    state: InvestigationState
    report: DecisionReport | None
    trace: tuple[TraceEvent, ...]
    handoffs: tuple[AgentHandoff, ...] = ()
    usage: BudgetUsage = field(default_factory=BudgetUsage)
    failure_code: str | None = None


class SpecialistAgent(Protocol):
    role: SpecialistRole

    def act(self, request: SpecialistInput) -> SpecialistOutput:
        ...


class DecisionValidator(Protocol):
    def validate(self, report: DecisionReport, state: InvestigationState) -> DecisionReport:
        ...


class FinalReportAssembler(Protocol):
    def assemble(self, state: InvestigationState) -> DecisionReport:
        ...
