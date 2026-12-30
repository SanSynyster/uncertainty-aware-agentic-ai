"""Structured report and evidence-reference validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .citations import EvidenceAliasMap
from .contracts import DecisionAction, EvidenceReference


class SemanticSupport(StrEnum):
    NOT_ASSESSED = "not_assessed"
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ValidatedClaim:
    text: str
    references: tuple[EvidenceReference, ...]
    citation_ids_valid: bool | None = None
    citations_visible: bool | None = None
    semantic_support: SemanticSupport = SemanticSupport.NOT_ASSESSED
    model_reported_support: bool | None = None

    @property
    def citations_present(self) -> bool:
        return bool(self.references)

    @property
    def supported(self) -> bool | None:
        """Compatibility view that preserves the unassessed third state."""
        if self.semantic_support is SemanticSupport.NOT_ASSESSED:
            return None
        return self.semantic_support is SemanticSupport.SUPPORTED


@dataclass(frozen=True)
class AgentReport:
    finding: str
    claims: tuple[ValidatedClaim, ...]
    decision: DecisionAction
    limitations: tuple[str, ...]
    uncertainty: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DecisionReport:
    """Decision-specific report contract after evidence references are resolved."""

    decision: DecisionAction
    claims: tuple[ValidatedClaim, ...] = ()
    explanation: str = ""
    requested_evidence: tuple[str, ...] = ()
    escalation_reason: str = ""


class EvidenceValidator:
    def validate_claim(
        self, text: str, references: tuple[EvidenceReference, ...], *,
        known_references: tuple[EvidenceReference, ...] | None = None,
        visible_references: tuple[EvidenceReference, ...] | None = None,
        semantic_support: SemanticSupport = SemanticSupport.NOT_ASSESSED,
        model_reported_support: bool | None = None,
    ) -> ValidatedClaim:
        known = None if known_references is None else set(known_references)
        visible = None if visible_references is None else set(visible_references)
        return ValidatedClaim(
            text=text,
            references=references,
            citation_ids_valid=None if known is None else all(ref in known for ref in references),
            citations_visible=None if visible is None else all(ref in visible for ref in references),
            semantic_support=semantic_support,
            model_reported_support=model_reported_support,
        )

    def validate_alias_claim(
        self, text: str, aliases: EvidenceAliasMap, alias_values: Sequence[str]
    ) -> ValidatedClaim:
        """Resolve exact case-local aliases before validating a claim."""
        references = tuple(aliases.resolve(alias) for alias in alias_values)
        return self.validate_claim(text, references, known_references=tuple(aliases.aliases.values()),
                                   visible_references=tuple(aliases.aliases.values()))

    def validate_decision_report(self, report: DecisionReport) -> DecisionReport:
        """Enforce requirements that differ by terminal decision."""
        if report.decision is DecisionAction.ACT:
            if not report.claims or any(
                not claim.citations_present or claim.citation_ids_valid is not True
                or claim.citations_visible is not True
                or claim.semantic_support in {SemanticSupport.UNSUPPORTED, SemanticSupport.INCONCLUSIVE}
                for claim in report.claims
            ):
                raise ValueError("ACT requires valid visible citations and no adverse semantic assessment")
        elif report.decision is DecisionAction.DEFER:
            if any(
                claim.citation_ids_valid is False or claim.citations_visible is False
                or (claim.text and not claim.references)
                for claim in report.claims
            ):
                raise ValueError("DEFER factual explanations require valid, visible citations")
        elif report.decision is DecisionAction.ACQUIRE_INFORMATION:
            if not report.requested_evidence:
                raise ValueError("ACQUIRE_INFORMATION requires requested evidence")
        elif report.decision is DecisionAction.ESCALATE:
            if not report.escalation_reason.strip():
                raise ValueError("ESCALATE requires a review reason")
        return report

    def validate_report(self, report: AgentReport) -> AgentReport:
        invalid = [claim for claim in report.claims if claim.semantic_support is SemanticSupport.SUPPORTED and not claim.references]
        if invalid:
            raise ValueError("Supported claims must have evidence references")
        if report.decision is DecisionAction.ACT and not report.claims:
            raise ValueError("ACT requires at least one structured claim")
        return report
