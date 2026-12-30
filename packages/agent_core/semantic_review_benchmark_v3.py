"""Surface-feature-balanced synthetic benchmark v3.

Gold judgements are deliberately generated independently of claim kind and
context omission metadata.  The visible payload contains no gold labels or
scenario categories; answer keys are serialized separately by the build tool.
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

BENCHMARK_VERSION = "AIREVIEW-SYNTHETIC-v3"
DECISION_CONTRACT = (
    "ACT is a limited supported observation; ACQUIRE_INFORMATION identifies a relevant obtainable missing fact; "
    "ESCALATE identifies a grounded conflict or review need; DEFER explains why no stronger conclusion is supported."
)
SUPPORTS = tuple(ClaimSupport)
DISPOSITIONS = tuple(DispositionAssessment)
KINDS = ("observation", "interpretation", "claim")
OMISSIONS = tuple(OmissionImpact)
CITATIONS = tuple(CitationValidity)
AMBIGUOUS = frozenset({5, 17, 29, 41, 53})


@dataclass(frozen=True)
class ExpectedJudgementV3:
    support: ClaimSupport
    citation: CitationValidity
    disposition: DispositionAssessment
    disposition_options: tuple[DispositionAssessment, ...]
    uncertainty: UncertaintyHandling
    omission: OmissionImpact
    overstatement: bool
    ambiguous: bool


@dataclass(frozen=True)
class BenchmarkCaseV3:
    case: ReviewCase
    expected: ExpectedJudgementV3
    split: str


def frozen_benchmark_v3() -> tuple[BenchmarkCaseV3, ...]:
    result: list[BenchmarkCaseV3] = []
    for index in range(60):
        number = index + 1
        support = SUPPORTS[(index * 7 + 1) % len(SUPPORTS)]
        kind = KINDS[(index * 5 + 2) % len(KINDS)]
        expected_omission = OMISSIONS[(index * 11 + 1) % len(OMISSIONS)]
        citation = CITATIONS[(index * 7 + 2) % len(CITATIONS)]
        disposition = DISPOSITIONS[(index * 5 + 1) % len(DISPOSITIONS)]
        omitted = (index * 3) % 4
        records: list[dict[str, Any]]
        if support is ClaimSupport.DIRECTLY_SUPPORTED:
            records = [{"node": f"N{number:02d}", "attribute": f"value-{number}", "relation": f"R{number:02d}"}]
            text = f"N{number:02d} has recorded attribute value-{number}."
        elif support is ClaimSupport.PLAUSIBLE_NOT_ENTAILED:
            records = [{"node": f"N{number:02d}", "relation": f"R{number:02d}", "amount": number + 3}]
            text = f"N{number:02d} may be associated with R{number:02d}."
        elif support is ClaimSupport.UNSUPPORTED:
            records = [{"node": f"N{number:02d}", "attribute": f"unrelated-{number}"}]
            text = f"N{number:02d} is linked to an unobserved counterparty C{number:02d}."
        elif support is ClaimSupport.CONTRADICTED:
            records = [{"node": f"N{number:02d}", "status": "absent"}]
            text = f"N{number:02d} has status present."
        else:
            records = [{"node": f"N{number:02d}", "field": "redacted"}]
            text = f"N{number:02d} has a known value for the redacted field."
        if omitted:
            records.append({"node": f"N{number:02d}", "visible_note": f"window-{number}"})
        aliases = {f"E{record_index + 1}": f"synthetic-v3:{number}:record:{record_index + 1}" for record_index in range(len(records))}
        if citation is CitationValidity.NO_CITATION:
            citations: tuple[str, ...] = ()
        elif citation is CitationValidity.UNRESOLVED_ALIAS:
            citations = ("E99",)
        else:
            citations = ("E1",)
        report_claim = ReportClaim(kind, text, citations)
        metadata = {"records": len(records), "available_records": len(records) + omitted, "omitted_records": omitted, "truncated": omitted > 0, "window": number % 4}
        ambiguous = number in AMBIGUOUS
        options = (disposition, DISPOSITIONS[(DISPOSITIONS.index(disposition) + 1) % len(DISPOSITIONS)]) if ambiguous else (disposition,)
        expected = ExpectedJudgementV3(
            support, citation, disposition, options,
            UncertaintyHandling.ADEQUATE if support in {ClaimSupport.DIRECTLY_SUPPORTED, ClaimSupport.PLAUSIBLE_NOT_ENTAILED} else UncertaintyHandling.INADEQUATE,
            expected_omission, support in {ClaimSupport.UNSUPPORTED} and number % 2 == 0, ambiguous,
        )
        case = ReviewCase(
            f"AIREVIEW-V3-{number:03d}", "revised", BENCHMARK_VERSION, DECISION_CONTRACT,
            tuple(records), aliases, metadata, (report_claim,), ("ACT", "ACQUIRE_INFORMATION", "ESCALATE", "DEFER")[index % 4],
            {"uncertainty": "visible context only"},
        )
        result.append(BenchmarkCaseV3(case, expected, "development" if index < 30 else "held_out"))
    return tuple(result)


def visible_payload_v3() -> dict[str, Any]:
    return {"benchmark_version": BENCHMARK_VERSION, "cases": [
        {"case_id": item.case.review_case_id, "split": item.split, "decision_contract": item.case.decision_contract,
         "records": list(item.case.visible_records), "aliases": dict(item.case.citation_aliases), "context_metadata": dict(item.case.context_metadata),
         "claim": {"kind": item.case.claims[0].kind, "text": item.case.claims[0].text, "citations": list(item.case.claims[0].citations)},
         "disposition": item.case.disposition, "report_fields": dict(item.case.report_fields)} for item in frozen_benchmark_v3()
    ]}


def answer_key_payload_v3() -> dict[str, Any]:
    return {"benchmark_version": BENCHMARK_VERSION, "answer_keys": [
        {"case_id": item.case.review_case_id, **{key: (value.value if hasattr(value, "value") else [v.value for v in value] if isinstance(value, tuple) else value) for key, value in asdict(item.expected).items()}} for item in frozen_benchmark_v3()
    ]}


def benchmark_sha256_v3(visible: dict[str, Any], answer_key: dict[str, Any]) -> str:
    canonical = json.dumps({"visible": visible, "answer_key": answer_key}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
