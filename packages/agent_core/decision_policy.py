"""Typed uncertainty-aware decision policy interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .contracts import AgentState, DecisionAction


@dataclass(frozen=True)
class Decision:
    action: DecisionAction
    reason_code: str
    probability: float | None = None
    calibrated: bool = False


class DecisionPolicy(Protocol):
    def decide(self, state: AgentState) -> Decision:
        ...


class ConservativePolicy:
    """A structural policy; its probability field is always explicitly uncalibrated."""

    def decide(self, state: AgentState) -> Decision:
        if not state.evidence:
            return Decision(DecisionAction.ACQUIRE_INFORMATION, "evidence_insufficient")
        if state.uncertainty.get("evidence") == "unavailable":
            return Decision(DecisionAction.ESCALATE, "evidence_tool_failure")
        return Decision(DecisionAction.ACT, "evidence_available")
