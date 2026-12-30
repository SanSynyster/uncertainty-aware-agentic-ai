"""Descriptive investigation metrics without implicit scientific loss assumptions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Iterable, Mapping

from .contracts import DecisionAction


class FailureSeverity(StrEnum):
    """Categorical operational severity; values are not numeric scores."""

    MINOR = "MINOR"
    MODERATE = "MODERATE"
    MAJOR = "MAJOR"
    CRITICAL = "CRITICAL"


class UnsupportedLossError(ValueError):
    """Raised when a decision/label loss has not been explicitly configured."""


@dataclass(frozen=True)
class CostMatrix:
    """Explicit decision/ground-truth losses.

    The only built-in pair is retained from the recovered contract. All other
    known-label pairs require caller-supplied values; no implicit confusion
    matrix or scientific cost assumptions are made. An unknown label has no
    computable loss and returns ``None``.
    """

    losses: Mapping[tuple[DecisionAction, str], float] = field(
        default_factory=lambda: MappingProxyType({(DecisionAction.ACT, "illicit"): 0.0})
    )

    def __post_init__(self) -> None:
        if not isinstance(self.losses, Mapping):
            raise TypeError("losses must be a mapping")
        copied: dict[tuple[DecisionAction, str], float] = {}
        for key, value in self.losses.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("loss keys must be (decision, ground_truth) pairs")
            try:
                decision = DecisionAction(key[0])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"unsupported loss decision: {key[0]!r}") from exc
            label = key[1]
            if not isinstance(label, str) or not label:
                raise ValueError("configured ground-truth labels must be non-empty strings")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError("configured losses must be finite, non-negative numbers")
            copied[(decision, label)] = float(value)
        object.__setattr__(self, "losses", MappingProxyType(copied))

    def loss(self, decision: DecisionAction, ground_truth: str | None) -> float | None:
        if ground_truth is None:
            return None
        try:
            key = (DecisionAction(decision), ground_truth)
        except (TypeError, ValueError) as exc:
            raise UnsupportedLossError("unsupported decision/ground-truth pair") from exc
        try:
            value = self.losses[key]
        except KeyError as exc:
            raise UnsupportedLossError(
                f"loss is not configured for decision={key[0].value}, label={ground_truth!r}"
            ) from exc
        return value


@dataclass(frozen=True)
class InvestigationEvaluation:
    """One investigation's descriptive counts and (optional) known labels."""

    case_id: str
    expected_evidence: frozenset[str]
    observed_evidence: frozenset[str]
    supported_claims: int = 0
    unsupported_claims: int = 0
    unverifiable_claims: int = 0
    valid_tool_calls: int = 0
    attempted_tool_calls: int = 0
    terminated: bool = False
    decision: DecisionAction | None = None
    iterations: int = 0
    handoffs: int = 0
    retries: int = 0
    tokens: int = 0
    estimated_cost: float = 0.0
    latency_seconds: float = 0.0
    failure_severities: tuple[FailureSeverity, ...] = ()

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("case_id is required")
        count_fields = (
            "supported_claims", "unsupported_claims", "unverifiable_claims",
            "valid_tool_calls", "attempted_tool_calls", "iterations", "handoffs",
            "retries", "tokens",
        )
        for name in count_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.valid_tool_calls > self.attempted_tool_calls:
            raise ValueError("valid_tool_calls cannot exceed attempted_tool_calls")
        if (
            not isfinite(self.estimated_cost)
            or not isfinite(self.latency_seconds)
            or self.estimated_cost < 0
            or self.latency_seconds < 0
        ):
            raise ValueError("cost and latency must be non-negative")
        if self.decision is not None:
            object.__setattr__(self, "decision", DecisionAction(self.decision))
        object.__setattr__(self, "failure_severities", tuple(FailureSeverity(item) for item in self.failure_severities))

    @property
    def matched_evidence_count(self) -> int:
        return len(self.expected_evidence & self.observed_evidence)

    @property
    def claim_count(self) -> int:
        return self.supported_claims + self.unsupported_claims + self.unverifiable_claims

    def metrics(self) -> dict[str, float | None]:
        """Return ratios; an unavailable denominator is represented by ``None``.

        Evidence completeness is matched expected evidence / expected evidence.
        Supported-claim rate counts all supported, unsupported, and unverifiable
        claims in its denominator. Tool validity is valid / attempted calls.
        """
        return {
            "evidence_completeness": _ratio(self.matched_evidence_count, len(self.expected_evidence)),
            "supported_claim_rate": _ratio(self.supported_claims, self.claim_count),
            "tool_validity": _ratio(self.valid_tool_calls, self.attempted_tool_calls),
        }


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def aggregate_investigations(
    investigations: Iterable[InvestigationEvaluation],
) -> dict[str, object]:
    """Aggregate descriptive metrics by micro-counts and decision frequencies.

    Cases with no denominator for a particular metric do not contribute to its
    numerator or denominator. If the aggregate denominator is zero, that
    metric is ``None``. The decision count map always includes every action.
    """
    rows = tuple(investigations)
    case_ids = [row.case_id for row in rows]
    if len(case_ids) != len(set(case_ids)):
        duplicates = sorted(case_id for case_id, count in Counter(case_ids).items() if count > 1)
        raise ValueError(f"duplicate case_id values: {', '.join(duplicates)}")
    decisions = Counter(row.decision.value for row in rows if row.decision is not None)
    expected = sum(len(row.expected_evidence) for row in rows)
    matched = sum(row.matched_evidence_count for row in rows)
    claims = sum(row.claim_count for row in rows)
    supported = sum(row.supported_claims for row in rows)
    attempted = sum(row.attempted_tool_calls for row in rows)
    valid = sum(row.valid_tool_calls for row in rows)
    return {
        "investigation_count": len(rows),
        "decision_counts": {action.value: decisions[action.value] for action in DecisionAction},
        "metrics": {
            "evidence_completeness": _ratio(matched, expected),
            "supported_claim_rate": _ratio(supported, claims),
            "tool_validity": _ratio(valid, attempted),
        },
    }
