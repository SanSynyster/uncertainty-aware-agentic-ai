"""Small, serialisable contracts shared by agents, tools and orchestration."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Mapping, Protocol

if TYPE_CHECKING:
    from .validation import DecisionReport


class DecisionAction(StrEnum):
    ACT = "ACT"
    ACQUIRE_INFORMATION = "ACQUIRE_INFORMATION"
    ESCALATE = "ESCALATE"
    DEFER = "DEFER"


class ExecutionStatus(StrEnum):
    READY = "READY"
    RUNNING = "RUNNING"
    ACTED = "ACTED"
    ESCALATED = "ESCALATED"
    DEFERRED = "DEFERRED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class EvidenceReference:
    """A source observation reference; model scores are not evidence references."""

    source: str
    record_key: str
    field: str
    dataset_version: str
    snapshot: int | None = None
    as_of: str | None = None
    lineage: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolContract:
    name: str
    description: str
    capabilities: tuple[str, ...]
    input_fields: tuple[str, ...]
    output_fields: tuple[str, ...]
    read_only: bool = True


@dataclass(frozen=True)
class ExecutionContext:
    case_id: str
    dataset_version: str
    observation_snapshot: int
    allowed_snapshots: tuple[int, ...]
    labels_allowed: bool = False
    future_observations_allowed: bool = False

    def permits_snapshot(self, snapshot: int) -> bool:
        return snapshot in self.allowed_snapshots and snapshot <= self.observation_snapshot


@dataclass(frozen=True)
class ToolFailure:
    code: str
    message: str
    retryable: bool = False


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    payload: Mapping[str, Any]
    evidence: tuple[EvidenceReference, ...] = ()
    usage_calls: int = 1
    usage_tokens: int = 0
    usage_cost: float = 0.0
    failure: ToolFailure | None = None


@dataclass(frozen=True)
class PlannedAction:
    """A structured, auditable action. ``tool_name=None`` means finish."""

    purpose: str
    tool_name: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    decision: DecisionAction | None = None
    reason_code: str = ""

    @property
    def fingerprint(self) -> str:
        args = tuple(sorted((str(k), repr(v)) for k, v in self.arguments.items()))
        return f"{self.tool_name}|{args}"


@dataclass
class ResourceBudget:
    max_iterations: int = 8
    max_tool_calls: int = 16
    max_retries: int = 2
    max_tokens: int = 8_000
    max_cost: float = 1.0
    max_seconds: float = 30.0
    acquisition_max_seconds: float | None = None
    reporting_reserve_seconds: float = 0.0
    reporting_max_seconds: float | None = None


@dataclass
class BudgetLedger:
    budget: ResourceBudget
    iterations: int = 0
    tool_calls: int = 0
    retries: int = 0
    tokens: int = 0
    cost: float = 0.0
    started_at: float = field(default_factory=time.monotonic)
    reporting_started_at: float | None = None

    def can_iterate(self) -> bool:
        return self.iterations < self.budget.max_iterations and self.elapsed_seconds() <= self.budget.max_seconds

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def begin_reporting(self) -> None:
        if self.reporting_started_at is None:
            self.reporting_started_at = time.monotonic()

    def phase_elapsed_seconds(self) -> float:
        start = self.reporting_started_at if self.reporting_started_at is not None else self.started_at
        return time.monotonic() - start

    def acquisition_available(self) -> bool:
        elapsed = self.elapsed_seconds()
        if elapsed > self.budget.max_seconds:
            return False
        if self.budget.acquisition_max_seconds is not None and elapsed > self.budget.acquisition_max_seconds:
            return False
        reserve = self.budget.reporting_reserve_seconds
        return reserve <= 0 or elapsed < self.budget.max_seconds - reserve

    def reporting_available(self) -> bool:
        if self.elapsed_seconds() > self.budget.max_seconds:
            return False
        limit = self.budget.reporting_max_seconds
        return limit is None or self.phase_elapsed_seconds() <= limit

    def reserve_tool(self, result: ToolResult | None = None) -> bool:
        calls = 1 if result is None else result.usage_calls
        tokens = 0 if result is None else result.usage_tokens
        cost = 0.0 if result is None else result.usage_cost
        if (
            self.tool_calls + calls > self.budget.max_tool_calls
            or self.tokens + tokens > self.budget.max_tokens
            or self.cost + cost > self.budget.max_cost
        ):
            return False
        self.tool_calls += calls
        self.tokens += tokens
        self.cost += cost
        return True


@dataclass
class AgentState:
    objective: str
    context: ExecutionContext
    budget: BudgetLedger
    status: ExecutionStatus = ExecutionStatus.READY
    evidence: list[EvidenceReference] = field(default_factory=list)
    observations: list[Mapping[str, Any]] = field(default_factory=list)
    claims: list[str] = field(default_factory=list)
    decision_report: DecisionReport | None = None
    decision: DecisionAction | None = None
    decision_reason: str = ""
    decision_explanation: str = ""
    provisional_candidate: Mapping[str, Any] | None = None
    reasoning_token_usage: int | None = None
    reasoning_token_usage_known: bool = False
    investigation_summary: Mapping[str, Any] = field(default_factory=dict)
    uncertainty: Mapping[str, float | str] = field(default_factory=dict)
    action_fingerprints: set[str] = field(default_factory=set)
    handoffs: list[str] = field(default_factory=list)
    phase: str = "acquisition"
    phase_budget_reason: str = ""


class AgentRole(Protocol):
    name: str

    def next_action(self, state: AgentState) -> PlannedAction:
        ...

    def observe(self, state: AgentState, result: ToolResult) -> None:
        ...
