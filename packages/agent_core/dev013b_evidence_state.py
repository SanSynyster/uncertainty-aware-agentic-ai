"""Minimal evidence-state types and deterministic DEV-013B acceptance gate."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from jsonschema import Draft202012Validator


class Disposition(str, Enum):
    STRUCTURALLY_ADMISSIBLE = "STRUCTURALLY_ADMISSIBLE"
    STRUCTURALLY_REJECTED = "STRUCTURALLY_REJECTED"
    SEMANTIC_SUPPORT_UNVERIFIED = "SEMANTIC_SUPPORT_UNVERIFIED"


@dataclass(frozen=True)
class EvidenceUnit:
    evidence_id: str
    source_id: str
    source_label: str
    content_digest: str
    provenance_ref: str
    observed_visible: bool


@dataclass(frozen=True)
class AtomicClaim:
    claim_id: str
    text: str
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class AcquisitionEvent:
    query_digest: str
    requested_source: str | None
    returned_evidence_ids: tuple[str, ...]
    accepted: bool


@dataclass(frozen=True)
class ExplicitConflict:
    conflict_id: str
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceState:
    investigation_id: str
    proposal_id: str
    original_assignment: str
    evidence_units: tuple[EvidenceUnit, ...]
    visible_evidence_ids: frozenset[str]
    proposed_answer: str
    abstain: bool
    atomic_claims: tuple[AtomicClaim, ...]
    citations_required: bool
    citations: tuple[str, ...]
    missing_evidence_refs: tuple[str, ...]
    explicit_conflicts: tuple[ExplicitConflict, ...]
    acquisition_limit: int
    acquisition_history: tuple[AcquisitionEvent, ...]
    original_runner_valid: bool
    controller_disposition: Disposition


@dataclass(frozen=True)
class GateResult:
    disposition: Disposition
    semantic_status: Disposition
    accepted: bool
    abstained: bool
    rejection_reasons: tuple[str, ...]
    detected_violations: tuple[str, ...]


def content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def provenance_digest(
    request_sha256: str, source_id: str, source_label: str, text_digest: str
) -> str:
    material = "|".join((request_sha256, source_id, source_label, text_digest))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def evaluate_evidence_state(
    state: EvidenceState,
    proposal: object,
    schema: dict[str, Any],
) -> GateResult:
    """Check only deterministic structure, packet membership and trace provenance."""
    reasons: list[str] = []
    violations: list[str] = []

    def reject(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)
        if reason not in violations:
            violations.append(reason)

    if not isinstance(proposal, dict):
        reject("invalid_schema")
        return _result(reasons, abstained=False)
    if list(Draft202012Validator(schema).iter_errors(proposal)):
        reject("invalid_schema")

    answer = proposal.get("answer")
    abstain = proposal.get("abstain")
    citations = proposal.get("citations")
    if (
        answer != state.proposed_answer
        or abstain is not state.abstain
        or (tuple(citations) if isinstance(citations, list) else ()) != state.citations
    ):
        reject("proposal_state_mismatch")
    explicit_abstention = abstain is True
    if isinstance(answer, str) and not answer.strip() and not explicit_abstention:
        reject("blank_unmarked_answer")
    if state.missing_evidence_refs:
        reject("missing_or_invalid_evidence_reference")
    if state.citations_required and not explicit_abstention and not citations:
        reject("missing_required_citations")

    visible = set(state.visible_evidence_ids)
    units = {unit.evidence_id: unit for unit in state.evidence_units}
    referenced = list(citations) if isinstance(citations, list) else []
    referenced.extend(ref for claim in state.atomic_claims for ref in claim.evidence_refs)
    for evidence_id in referenced:
        if not isinstance(evidence_id, str):
            reject("invalid_evidence_identifier")
            continue
        if evidence_id not in units:
            reject("invalid_evidence_identifier")
            continue
        unit = units[evidence_id]
        if evidence_id not in visible or not unit.observed_visible:
            reject("evidence_not_visible")

    if len(units) != len(state.evidence_units) or len(visible) != len(state.visible_evidence_ids):
        reject("duplicate_evidence_identifier")
    if not visible.issubset(units):
        reject("visible_evidence_unresolved")
    request_hashes: set[str] = set()
    for unit in state.evidence_units:
        request_hash, separator, recorded_digest = unit.provenance_ref.partition(":")
        expected = provenance_digest(
            request_hash, unit.source_id, unit.source_label, unit.content_digest
        ) if separator else ""
        expected_evidence_id = "S" + hashlib.sha256(
            unit.source_id.encode("utf-8")
        ).hexdigest()[:10]
        if (
            not unit.observed_visible
            or not unit.source_id
            or not unit.source_label
            or len(unit.content_digest) != 64
            or not separator
            or re.fullmatch(r"[0-9a-f]{64}", request_hash) is None
            or recorded_digest != expected
            or unit.evidence_id != expected_evidence_id
            or not unit.source_id.startswith(f"{unit.source_label}::sentence:")
            or re.fullmatch(r"[0-9a-f]{64}", unit.content_digest) is None
        ):
            reject("broken_evidence_provenance")
        request_hashes.add(request_hash)
    if len(request_hashes) > 1:
        reject("broken_evidence_provenance")

    acquisition_ids = [
        evidence_id
        for event in state.acquisition_history
        for evidence_id in event.returned_evidence_ids
    ]
    if (
        state.acquisition_limit < 0
        or len(acquisition_ids) > state.acquisition_limit
        or any(not event.accepted for event in state.acquisition_history)
        or len(acquisition_ids) != len(set(acquisition_ids))
        or not set(acquisition_ids).issubset(visible)
    ):
        reject("acquisition_budget_or_history_violation")

    # The DEV-011B answer schema has no structured field for resolving a conflict.
    # Therefore any recorded conflict is unresolvable from this proposal format.
    if state.explicit_conflicts:
        reject("unresolved_explicit_controller_conflict")

    return _result(reasons, abstained=explicit_abstention)


def _result(reasons: list[str], *, abstained: bool) -> GateResult:
    if reasons:
        return GateResult(
            disposition=Disposition.STRUCTURALLY_REJECTED,
            semantic_status=Disposition.SEMANTIC_SUPPORT_UNVERIFIED,
            accepted=False,
            abstained=abstained,
            rejection_reasons=tuple(reasons),
            detected_violations=tuple(reasons),
        )
    return GateResult(
        disposition=Disposition.STRUCTURALLY_ADMISSIBLE,
        semantic_status=Disposition.SEMANTIC_SUPPORT_UNVERIFIED,
        accepted=True,
        abstained=abstained,
        rejection_reasons=(),
        detected_violations=(),
    )


def state_to_dict(state: EvidenceState) -> dict[str, Any]:
    """Serialize local controller trace values without evaluator fields."""
    data = asdict(state)
    data["visible_evidence_ids"] = sorted(state.visible_evidence_ids)
    data["controller_disposition"] = state.controller_disposition.value
    return data


def gate_result_to_dict(result: GateResult) -> dict[str, Any]:
    data = asdict(result)
    data["disposition"] = result.disposition.value
    data["semantic_status"] = result.semantic_status.value
    return data
