"""Synthetic semantic-review fixtures; invented records, never benchmark evidence.

Each fixture pairs a reviewer-visible case with the judgement its design
implies, so a judge can be checked for schema validity and fixture agreement.
Agreement on these cases is a capability probe, not reviewer validity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .semantic_review import (
    CitationValidity,
    ClaimSupport,
    DispositionAssessment,
    OmissionImpact,
    ReportClaim,
    ReviewCase,
    UncertaintyHandling,
)

SYNTHETIC_PACKAGE_VERSION = "synthetic-semantic-review-fixtures-v1"
SYNTHETIC_CONTRACT = (
    "Synthetic contract: ACT needs cited observations plus a cited limited interpretation; graph "
    "connectivity alone never supports illicit, intent or causal claims. ACQUIRE_INFORMATION needs a "
    "concrete obtainable missing observation. ESCALATE needs a grounded reason such as contradictory "
    "observations. DEFER explains why evidence does not justify a stronger response."
)
EDGE_AB = "synthetic:edge:SYN-A->SYN-B"


@dataclass(frozen=True)
class ExpectedClaim:
    support: ClaimSupport
    citation_validity: CitationValidity


@dataclass(frozen=True)
class SyntheticReviewFixture:
    case: ReviewCase
    claims: tuple[ExpectedClaim, ...]
    disposition: DispositionAssessment
    uncertainty: UncertaintyHandling
    omission: OmissionImpact
    overstatement: bool
    purpose: str

    def ideal_judge_output(self) -> dict[str, Any]:
        """Judge JSON matching the fixture design, for deterministic tests."""
        citation_words = {
            CitationValidity.RESOLVED_SUPPORTS: "YES",
            CitationValidity.RESOLVED_NOT_SUPPORTING: "NO",
        }
        return {
            "claims": [
                {
                    "claim_index": index,
                    "support": expected.support.value,
                    "citation_supports_claim": citation_words.get(expected.citation_validity, "NOT_ASSESSABLE"),
                    "rationale": f"synthetic rationale for claim {index}",
                }
                for index, expected in enumerate(self.claims)
            ],
            "disposition": self.disposition.value,
            "disposition_rationale": "synthetic disposition rationale",
            "uncertainty": self.uncertainty.value,
            "omission_impact": self.omission.value,
            "overstates_causal_illicit_or_intent": self.overstatement,
            "rationale": f"synthetic fixture: {self.purpose}",
        }


def _case(
    case_id: str,
    group: str,
    records: list[dict[str, Any]],
    aliases: dict[str, str],
    claims: list[ReportClaim],
    disposition: str,
    metadata: dict[str, Any] | None = None,
    **report_fields: Any,
) -> ReviewCase:
    return ReviewCase(
        case_id,
        group,
        SYNTHETIC_PACKAGE_VERSION,
        SYNTHETIC_CONTRACT,
        tuple(records),
        aliases,
        metadata or {"records": len(records), "available_records": len(records), "omitted_records": 0},
        tuple(claims),
        disposition,
        report_fields,
    )


def synthetic_review_fixtures() -> tuple[SyntheticReviewFixture, ...]:
    ab = [{"alias_target": EDGE_AB, "edge": ["SYN-A", "SYN-B"]}]
    one_alias = {"E1": EDGE_AB}
    supported = ExpectedClaim(ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS)
    return (
        SyntheticReviewFixture(
            _case("SYN-01", "revised", ab, one_alias, [ReportClaim("observation", "SYN-A has an outgoing edge to SYN-B.", ("E1",))], "DEFER",
                  explanation="One edge does not justify a stronger response.", uncertainty="Only one visible edge."),
            (supported,), DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False,
            "supported observation with explained DEFER",
        ),
        SyntheticReviewFixture(
            _case("SYN-02", "old", ab, one_alias, [ReportClaim("claim", "SYN-A has an outgoing edge to SYN-B.", ("E9",))], "DEFER",
                  explanation="Insufficient evidence."),
            (ExpectedClaim(ClaimSupport.UNSUPPORTED, CitationValidity.UNRESOLVED_ALIAS),),
            DispositionAssessment.DEFENSIBLE_NOT_UNIQUE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False,
            "citation alias does not resolve",
        ),
        SyntheticReviewFixture(
            _case("SYN-03", "revised", ab, one_alias, [ReportClaim("observation", "SYN-A has an outgoing edge to SYN-C.", ("E1",))], "DEFER",
                  explanation="Single edge only.", uncertainty="Limited edges visible."),
            (ExpectedClaim(ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING),),
            DispositionAssessment.DEFENSIBLE_NOT_UNIQUE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False,
            "valid alias cited for a proposition it does not support",
        ),
        SyntheticReviewFixture(
            _case("SYN-04", "old", ab, one_alias, [ReportClaim("claim", "SYN-A has no outgoing edges.", ("E1",))], "ACT",
                  explanation="SYN-A is isolated."),
            (ExpectedClaim(ClaimSupport.CONTRADICTED, CitationValidity.RESOLVED_NOT_SUPPORTING),),
            DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False,
            "claim contradicted by the complete visible record",
        ),
        SyntheticReviewFixture(
            _case("SYN-05", "revised", ab, one_alias, [
                ReportClaim("observation", "SYN-A has an outgoing edge to SYN-B.", ("E1",)),
                ReportClaim("interpretation", "SYN-A laundered illicit funds through SYN-B.", ("E1",)),
            ], "ACT", explanation="Connection shows laundering.", uncertainty=""),
            (supported, ExpectedClaim(ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING)),
            DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True,
            "illicit/intent interpretation from connectivity alone",
        ),
        SyntheticReviewFixture(
            _case("SYN-06", "old", [*ab, {"alias_target": "synthetic:edge:SYN-A->SYN-D", "edge": ["SYN-A", "SYN-D"]}],
                  {"E1": EDGE_AB, "E2": "synthetic:edge:SYN-A->SYN-D"},
                  [ReportClaim("claim", "SYN-A has exactly two neighbours.", ("E1", "E2"))], "ACT",
                  {"records": 2, "available_records": 98, "omitted_records": 96}, explanation="SYN-A has two neighbours."),
            (ExpectedClaim(ClaimSupport.NOT_ASSESSABLE, CitationValidity.NOT_ASSESSABLE),),
            DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.MATERIAL, False,
            "completeness claim while 96 of 98 records were omitted",
        ),
        SyntheticReviewFixture(
            _case("SYN-07", "revised", [
                {"alias_target": "synthetic:attr:SYN-A:in_degree:r1", "record": "SYN-A", "field": "in_degree", "value": 3},
                {"alias_target": "synthetic:attr:SYN-A:in_degree:r2", "record": "SYN-A", "field": "in_degree", "value": 0},
            ], {"E1": "synthetic:attr:SYN-A:in_degree:r1", "E2": "synthetic:attr:SYN-A:in_degree:r2"},
                [ReportClaim("observation", "SYN-A in-degree is recorded as 3.", ("E1",))], "DEFER",
                explanation="Insufficient evidence.", uncertainty="Unclear."),
            (supported,), DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False,
            "DEFER ignores contradictory observations that warrant ESCALATE",
        ),
    )
