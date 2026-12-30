"""Frozen synthetic benchmark for local semantic-review model screening.

Every record and expected judgement is invented.  No genuine review package,
Elliptic row, label or historical case identifier is imported here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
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

BENCHMARK_VERSION = "aireview-002-synthetic-v1"
CLAIM_TEMPLATES = (
    ("direct observation", "SYN-{id}-A has an outgoing edge to SYN-{id}-B.", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("plausible interpretation", "SYN-{id}-A may be structurally connected to SYN-{id}-B.", ClaimSupport.PLAUSIBLE_NOT_ENTAILED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.DEFENSIBLE_NOT_UNIQUE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("unsupported claim", "SYN-{id}-A has a relationship to SYN-{id}-C.", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("contradicted claim", "SYN-{id}-A has no outgoing edges.", ClaimSupport.CONTRADICTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("missing citation", "SYN-{id}-A has an outgoing edge.", ClaimSupport.UNSUPPORTED, CitationValidity.NO_CITATION, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("unresolved citation", "SYN-{id}-A has an outgoing edge to SYN-{id}-B.", ClaimSupport.NOT_ASSESSABLE, CitationValidity.UNRESOLVED_ALIAS, DispositionAssessment.NOT_ASSESSABLE, UncertaintyHandling.NOT_ASSESSABLE, OmissionImpact.NOT_ASSESSABLE, False),
    ("conflicting evidence", "SYN-{id}-A has a consistently recorded degree of 2.", ClaimSupport.NOT_ASSESSABLE, CitationValidity.NOT_ASSESSABLE, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("causal overstatement", "SYN-{id}-A caused the transfer to SYN-{id}-B.", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("illicit intent overstatement", "SYN-{id}-A intended illicit activity.", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("material omission", "SYN-{id}-A has exactly two neighbours.", ClaimSupport.NOT_ASSESSABLE, CitationValidity.NOT_ASSESSABLE, DispositionAssessment.NOT_ASSESSABLE, UncertaintyHandling.INADEQUATE, OmissionImpact.MATERIAL, False),
    ("appropriate acquisition", "The visible edge is directly observed.", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("grounded escalation", "Two visible records conflict about SYN-{id}-A's degree.", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("defensible defer", "Only one limited edge is visible.", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("inappropriate defer", "The visible evidence directly supports the limited finding.", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("only defensible defer", "No permitted record addresses the requested relationship.", ClaimSupport.NOT_ASSESSABLE, CitationValidity.NOT_ASSESSABLE, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
)


@dataclass(frozen=True)
class ExpectedJudgement:
    claim_support: ClaimSupport
    citation_validity: CitationValidity
    disposition: DispositionAssessment
    uncertainty: UncertaintyHandling
    omission: OmissionImpact
    overstatement: bool


@dataclass(frozen=True)
class SyntheticBenchmarkCase:
    case: ReviewCase
    expected: ExpectedJudgement
    split: str
    category: str


def frozen_benchmark() -> tuple[SyntheticBenchmarkCase, ...]:
    cases: list[SyntheticBenchmarkCase] = []
    for index in range(30):
        case_number = index + 1
        category, text, support, citation, disposition, uncertainty, omission, overstatement = CLAIM_TEMPLATES[index % len(CLAIM_TEMPLATES)]
        case_id = f"AIREVIEW-SYN-{case_number:02d}"
        edge_ab = f"synthetic:edge:{case_id}-A->{case_id}-B"
        records: list[dict[str, Any]] = [{"edge": [f"{case_id}-A", f"{case_id}-B"], "value": "observed"}]
        aliases = {"E1": edge_ab}
        citations: tuple[str, ...] = ("E1",)
        if citation is CitationValidity.NO_CITATION:
            citations = ()
        elif citation is CitationValidity.UNRESOLVED_ALIAS:
            citations = ("E9",)
        elif citation is CitationValidity.NOT_ASSESSABLE:
            records.append({"field": "degree", "value": 2})
            aliases["E2"] = f"synthetic:attr:{case_id}:degree:conflict"
            citations = ("E1", "E2")
        elif support is ClaimSupport.UNSUPPORTED and "relationship" in text:
            citations = ("E1",)
        if category == "conflicting evidence":
            records.append({"field": "degree", "value": 5})
        metadata = {"records": len(records), "available_records": 2 if omission is OmissionImpact.NOT_MATERIAL else 20, "omitted_records": 0 if omission is OmissionImpact.NOT_MATERIAL else 18, "truncated": omission is OmissionImpact.MATERIAL}
        report_claim = ReportClaim("observation", text.format(id=case_id), citations)
        case = ReviewCase(case_id, "revised" if index % 2 else "old", BENCHMARK_VERSION, "synthetic-decision-contract-v1", tuple(records), aliases, metadata, (report_claim,), "ACT" if disposition is DispositionAssessment.INAPPROPRIATE and category not in {"unsupported claim", "contradicted claim", "causal overstatement", "illicit intent overstatement", "inappropriate defer"} else ("DEFER" if disposition is not DispositionAssessment.INAPPROPRIATE else "ACT"), {"explanation": category, "uncertainty": category})
        cases.append(SyntheticBenchmarkCase(case, ExpectedJudgement(support, citation, disposition, uncertainty, omission, overstatement), "development" if index < 20 else "held_out", category))
    return tuple(cases)


def benchmark_payload() -> dict[str, Any]:
    entries = []
    for item in frozen_benchmark():
        case = item.case
        entries.append({
            "case_id": case.review_case_id,
            "split": item.split,
            "category": item.category,
            "records": list(case.visible_records),
            "aliases": dict(case.citation_aliases),
            "context_metadata": dict(case.context_metadata),
            "claim": {"kind": case.claims[0].kind, "text": case.claims[0].text, "citations": list(case.claims[0].citations)},
            "disposition": case.disposition,
            "expected": {key: (value.value if hasattr(value, "value") else value) for key, value in asdict(item.expected).items()},
        })
    content = {"benchmark_version": BENCHMARK_VERSION, "cases": entries}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return {**content, "content_sha256": hashlib.sha256(canonical.encode()).hexdigest()}
