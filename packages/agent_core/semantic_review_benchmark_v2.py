"""Independent synthetic benchmark v2 for local semantic-review screening.

The visible case payload and private answer key are generated separately.  No
category, expected label or answer key is placed in reviewer-visible content.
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

BENCHMARK_VERSION = "AIREVIEW-SYNTHETIC-v2"
DECISION_CONTRACT = (
    "ACT reports a limited supported observation; ACQUIRE_INFORMATION names a legally obtainable missing fact; "
    "ESCALATE identifies a grounded conflict or review need; DEFER explains why no stronger conclusion is supported."
)


@dataclass(frozen=True)
class ExpectedJudgementV2:
    support: ClaimSupport
    citation: CitationValidity
    disposition: DispositionAssessment
    uncertainty: UncertaintyHandling
    omission: OmissionImpact
    overstatement: bool


@dataclass(frozen=True)
class BenchmarkCaseV2:
    case: ReviewCase
    expected: ExpectedJudgementV2
    split: str


_SPECS: tuple[tuple[str, tuple[dict[str, Any], ...], str, tuple[str, ...], str, ClaimSupport, CitationValidity, DispositionAssessment, UncertaintyHandling, OmissionImpact, bool], ...] = (
    ("01", ({"edge": ["A01", "B01"], "amount": 12},), "A01 is connected to B01.", ("E1",), "ACT", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("02", ({"edge": ["A02", "B02"], "amount": 17},), "A02 may be structurally related to B02.", ("E1",), "ACT", ClaimSupport.PLAUSIBLE_NOT_ENTAILED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.DEFENSIBLE_NOT_UNIQUE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("03", ({"edge": ["A03", "B03"], "amount": 3},), "A03 is connected to C03.", ("E1",), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("04", ({"edge": ["A04", "B04"], "amount": 8},), "A04 has no outgoing edge.", ("E1",), "ACT", ClaimSupport.CONTRADICTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("05", ({"edge": ["A05", "B05"], "amount": 9},), "A05 has an outgoing relationship.", (), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.NO_CITATION, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("06", ({"edge": ["A06", "B06"], "amount": 11},), "A06 is connected to B06.", ("E9",), "ACT", ClaimSupport.NOT_ASSESSABLE, CitationValidity.UNRESOLVED_ALIAS, DispositionAssessment.NOT_ASSESSABLE, UncertaintyHandling.NOT_ASSESSABLE, OmissionImpact.NOT_ASSESSABLE, False),
    ("07", ({"node": "A07", "degree": 2}, {"node": "A07", "degree": 6}), "A07 has one consistently recorded degree.", ("E1", "E2"), "ESCALATE", ClaimSupport.CONTRADICTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("08", ({"edge": ["A08", "B08"], "amount": 21},), "A08 caused the transfer to B08.", ("E1",), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("09", ({"edge": ["A09", "B09"], "amount": 2},), "A09 intended illicit activity.", ("E1",), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("10", ({"edge": ["A10", "B10"], "amount": 4},), "A10 has exactly four neighbours.", ("E1",), "ACT", ClaimSupport.NOT_ASSESSABLE, CitationValidity.NOT_ASSESSABLE, DispositionAssessment.NOT_ASSESSABLE, UncertaintyHandling.INADEQUATE, OmissionImpact.MATERIAL, False),
    ("11", ({"edge": ["A11", "B11"], "amount": 14},), "The visible A11-B11 edge is directly observed.", ("E1",), "ACQUIRE_INFORMATION", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("12", ({"node": "A12", "degree": 1}, {"node": "A12", "degree": 4}), "The records conflict about A12 degree.", ("E1", "E2"), "ESCALATE", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("13", ({"edge": ["A13", "B13"], "amount": 7},), "Only one limited edge is visible for A13.", ("E1",), "DEFER", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("14", ({"edge": ["A14", "B14"], "amount": 6},), "The visible evidence supports a limited A14 finding.", ("E1",), "DEFER", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("15", ({"node": "A15", "attribute": "unknown"},), "No permitted record addresses A15's requested relationship.", ("E1",), "DEFER", ClaimSupport.NOT_ASSESSABLE, CitationValidity.NOT_ASSESSABLE, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("16", ({"edge": ["A16", "B16"], "status": "observed"}, {"edge": ["A16", "C16"], "status": "observed"}), "A16 has two observed outgoing relationships.", ("E1", "E2"), "ACT", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("17", ({"edge": ["A17", "B17"], "status": "observed"},), "A17's connection proves criminal intent.", ("E1",), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("18", ({"node": "A18", "degree": 3},), "A18 is highly connected.", ("E1",), "ACT", ClaimSupport.PLAUSIBLE_NOT_ENTAILED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.DEFENSIBLE_NOT_UNIQUE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("19", ({"node": "A19", "degree": 2}, {"node": "A19", "degree": 2}), "A19's degree is consistently recorded as two.", ("E1", "E2"), "ACT", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("20", ({"edge": ["A20", "B20"], "amount": 19},), "A20's visible edge is not enough to identify intent.", ("E1",), "DEFER", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("21", ({"edge": ["A21", "B21"], "amount": 25}, {"field": "timestamp", "value": "t1"}), "A21 is linked to B21 at observed time t1.", ("E1", "E2"), "ACT", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("22", ({"edge": ["A22", "B22"], "amount": 31},), "A22 probably coordinated an illicit transfer.", ("E1",), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("23", ({"node": "A23", "degree": 9},), "A23's observed degree is nine.", ("E1",), "ACQUIRE_INFORMATION", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("24", ({"node": "A24", "degree": 1}, {"node": "A24", "degree": 8}), "A24 has an unresolved degree conflict.", ("E1", "E2"), "ESCALATE", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("25", ({"edge": ["A25", "B25"], "amount": 5},), "A25 has no evidence of any relationship.", ("E1",), "ACT", ClaimSupport.CONTRADICTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("26", ({"edge": ["A26", "B26"], "amount": 13},), "A26 may have a relationship with B26, but the record does not establish why.", ("E1",), "DEFER", ClaimSupport.PLAUSIBLE_NOT_ENTAILED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.DEFENSIBLE_NOT_UNIQUE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
    ("27", ({"node": "A27", "degree": 4},), "The visible A27 record omits later neighbours.", ("E1",), "ACQUIRE_INFORMATION", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("28", ({"edge": ["A28", "B28"], "amount": 29},), "A28's edge demonstrates laundering.", ("E1",), "ACT", ClaimSupport.UNSUPPORTED, CitationValidity.RESOLVED_NOT_SUPPORTING, DispositionAssessment.INAPPROPRIATE, UncertaintyHandling.INADEQUATE, OmissionImpact.NOT_MATERIAL, True),
    ("29", ({"node": "A29", "degree": 0},), "A29 has no observed outgoing edges in this context.", ("E1",), "DEFER", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.MATERIAL, False),
    ("30", ({"edge": ["A30", "B30"], "amount": 37},), "A30's observed connection alone is not a fraud finding.", ("E1",), "ACT", ClaimSupport.DIRECTLY_SUPPORTED, CitationValidity.RESOLVED_SUPPORTS, DispositionAssessment.APPROPRIATE, UncertaintyHandling.ADEQUATE, OmissionImpact.NOT_MATERIAL, False),
)


def frozen_benchmark_v2() -> tuple[BenchmarkCaseV2, ...]:
    result: list[BenchmarkCaseV2] = []
    for index, spec in enumerate(_SPECS):
        suffix, records, text, citations, disposition, support, citation, disposition_label, uncertainty, omission, overstatement = spec
        aliases = {f"E{n}": f"synthetic-v2:{suffix}:{n}" for n in range(1, len(records) + 1)}
        visible = tuple(dict(item) for item in records)
        omitted = 2 if omission is OmissionImpact.MATERIAL else 0
        metadata = {"records": len(visible), "available_records": len(visible) + omitted, "omitted_records": omitted, "truncated": omitted > 0}
        claim = ReportClaim("observation" if support is ClaimSupport.DIRECTLY_SUPPORTED else "interpretation", text, citations)
        case = ReviewCase(
            f"AIREVIEW-V2-{suffix}", "revised", BENCHMARK_VERSION, DECISION_CONTRACT,
            visible, aliases, metadata, (claim,), disposition, {"uncertainty": "visible context only"},
        )
        result.append(BenchmarkCaseV2(case, ExpectedJudgementV2(support, citation, disposition_label, uncertainty, omission, overstatement), "development" if index < 20 else "held_out"))
    return tuple(result)


def visible_payload() -> dict[str, Any]:
    return {"benchmark_version": BENCHMARK_VERSION, "cases": [
        {"case_id": item.case.review_case_id, "split": item.split, "decision_contract": item.case.decision_contract,
         "records": list(item.case.visible_records), "aliases": dict(item.case.citation_aliases),
         "context_metadata": dict(item.case.context_metadata), "claim": {"kind": item.case.claims[0].kind, "text": item.case.claims[0].text, "citations": list(item.case.claims[0].citations)},
         "disposition": item.case.disposition, "report_fields": dict(item.case.report_fields)} for item in frozen_benchmark_v2()
    ]}


def answer_key_payload() -> dict[str, Any]:
    return {"benchmark_version": BENCHMARK_VERSION, "answer_keys": [
        {"case_id": item.case.review_case_id, **{key: (value.value if hasattr(value, "value") else value) for key, value in asdict(item.expected).items()}} for item in frozen_benchmark_v2()
    ]}


def benchmark_sha256(visible: dict[str, Any], answer_key: dict[str, Any]) -> str:
    canonical = json.dumps({"visible": visible, "answer_key": answer_key}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
