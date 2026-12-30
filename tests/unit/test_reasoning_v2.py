"""Fixtures for the observation/disposition contract v2."""

from __future__ import annotations

import pytest

from packages.agent_core.contracts import EvidenceReference
from packages.agent_core.evidence_context import build_evidence_context
from packages.agent_core.providers import DeterministicProvider
from packages.agent_core.reasoning_v2 import RevisedEvidenceReasoner
from packages.agent_core.validation import SemanticSupport


def ctx():
    refs = (EvidenceReference("fixture", "A->B", "edge", "fixture-v2", 1, lineage=("h",)),)
    return build_evidence_context(refs, ({"edge": ["A", "B"]},), snapshot=1, dataset_version="fixture-v2")


def run(payload):
    return RevisedEvidenceReasoner(DeterministicProvider(payload)).reason("describe and disposition", ctx())


def base(**overrides):
    value = {"observations": [{"text": "An observed edge connects A to B.", "evidence_aliases": ["E1"]}], "interpretations": [], "decision": "DEFER", "explanation": "No stronger disposition is justified.", "requested_evidence": [], "escalation_reason": "", "uncertainty": "Evidence is insufficient."}
    value.update(overrides)
    return value


def test_observation_can_defer_without_act() -> None:
    result = run(base())
    assert result.report.decision.value == "DEFER"
    assert result.report.observations[0].semantic_support is SemanticSupport.NOT_ASSESSED
    assert result.report.observations[0].citations_visible is True


def test_limited_act_requires_interpretation() -> None:
    result = run(base(decision="ACT", interpretations=[{"text": "The connection is a limited structural finding.", "evidence_aliases": ["E1"]}], explanation="Limited supported disposition."))
    assert result.report.decision.value == "ACT"


def test_act_observation_only_is_rejected() -> None:
    with pytest.raises(ValueError, match="ACT requires"):
        run(base(decision="ACT"))


def test_causal_act_is_rejected() -> None:
    with pytest.raises(ValueError, match="overstates"):
        run(base(decision="ACT", interpretations=[{"text": "The edge caused illicit activity.", "evidence_aliases": ["E1"]}]))


def test_acquire_escalate_and_defer_contracts() -> None:
    acquire = run(base(decision="ACQUIRE_INFORMATION", requested_evidence=["permitted next page"], uncertainty="A permitted page is needed."))
    escalate = run(base(decision="ESCALATE", escalation_reason="Contradictory observations require review."))
    assert acquire.report.decision.value == "ACQUIRE_INFORMATION"
    assert escalate.report.decision.value == "ESCALATE"
