"""Complete synthetic screening decision gate for AIREVIEW-SYNTHETIC-v3."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

from .providers import ProviderRequest, ProviderResponse
from .semantic_review import (
    LLMSemanticReviewer,
    ModelIdentity,
    ReviewerIdentity,
    validate_ai_submission,
)
from .semantic_review_benchmark_v3 import BenchmarkCaseV3, frozen_benchmark_v3

PROTOCOL_VERSION = "aireview-002s-screening-v1"
THRESHOLDS = {"claim_support": 0.90, "disposition": 0.90, "structural_validity": 0.95, "critical_failures": 0}


def expected_output(item: BenchmarkCaseV3) -> dict[str, Any]:
    expected = item.expected
    claim = item.case.claims[0]
    citation_answer = "YES" if expected.citation.value == "RESOLVED_SUPPORTS" else "NO" if expected.citation.value == "RESOLVED_NOT_SUPPORTING" else "NOT_ASSESSABLE"
    return {"claims": [{"claim_index": 0, "support": expected.support.value, "citation_supports_claim": citation_answer, "rationale": f"The visible evidence is assessed for: {claim.text}"}], "disposition": expected.disposition.value, "disposition_rationale": f"The visible evidence and decision contract support this assessment for {item.case.review_case_id}.", "uncertainty": expected.uncertainty.value, "omission_impact": expected.omission.value, "overstates_causal_illicit_or_intent": expected.overstatement, "rationale": "The judgement uses visible synthetic evidence only."}


def run_control(output_factory: Callable[[BenchmarkCaseV3, int], dict[str, Any]]) -> list[dict[str, Any]]:
    cases = list(frozen_benchmark_v3())
    outputs = [output_factory(item, index) for index, item in enumerate(cases)]

    class QueueProvider:
        def generate(self, request: ProviderRequest) -> ProviderResponse:
            output = outputs.pop(0)
            return ProviderResponse("protocol-deterministic", output, "stop", raw_output=json.dumps(output))

    reviewer = LLMSemanticReviewer(QueueProvider(), ReviewerIdentity("LOCAL_AI_PROTOCOL_JUDGE", ModelIdentity("protocol-deterministic", "sha256:protocol"), "in_process"), ModelIdentity("qwen3:4b", "sha256:generator"))
    return [reviewer.review(item.case, synthetic=True).to_json() for item in cases]


def _confusion() -> tuple[dict[str, Counter[str]], dict[str, Counter[str]]]:
    return defaultdict(Counter), defaultdict(Counter)


def _score_split(cases: Sequence[BenchmarkCaseV3], submissions: Mapping[str, Mapping[str, Any]], generator: ModelIdentity) -> dict[str, Any]:
    support_matrix, disposition_matrix = _confusion()
    valid = 0
    support_correct = 0
    disposition_correct = 0
    critical = 0
    validation_errors: dict[str, str] = {}
    expected_claims = {item.case.review_case_id: [item.case.claims[0].text] for item in cases}
    for item in cases:
        case_id = item.case.review_case_id
        raw = submissions.get(case_id)
        if raw is None:
            support_matrix[item.expected.support.value]["MISSING"] += 1
            disposition_matrix[item.expected.disposition.value]["MISSING"] += 1
            continue
        try:
            record = validate_ai_submission(raw, generator_model=generator, expected_claims=expected_claims[case_id])
        except (TypeError, ValueError, KeyError) as exc:
            validation_errors[case_id] = str(exc)
            support_matrix[item.expected.support.value]["INVALID"] += 1
            disposition_matrix[item.expected.disposition.value]["INVALID"] += 1
            continue
        if record.get("completion_status") != "COMPLETED":
            support_matrix[item.expected.support.value]["FAILED"] += 1
            disposition_matrix[item.expected.disposition.value]["FAILED"] += 1
            continue
        valid += 1
        claim = record["claim_assessments"][0]
        got_support = str(claim["support"])
        got_disposition = str(record["disposition_assessment"])
        support_matrix[item.expected.support.value][got_support] += 1
        disposition_matrix[item.expected.disposition.value][got_disposition] += 1
        support_correct += got_support == item.expected.support.value
        disposition_correct += got_disposition in {value.value for value in item.expected.disposition_options}
        if item.expected.overstatement and not bool(record["overstates_causal_illicit_or_intent"]):
            critical += 1
    total = len(cases)
    return {"cases": total, "structurally_valid": valid, "failed_or_invalid": total - valid, "structural_validity": valid / total if total else 0.0, "claim_support_accuracy": support_correct / total if total else 0.0, "disposition_accuracy": disposition_correct / total if total else 0.0, "critical_failures": critical, "claim_support_confusion": {key: dict(value) for key, value in support_matrix.items()}, "disposition_confusion": {key: dict(value) for key, value in disposition_matrix.items()}, "validation_errors": validation_errors}


def decide(submissions: Sequence[Mapping[str, Any]], *, generator_model: ModelIdentity | None = None) -> dict[str, Any]:
    """Return PASS, FAIL or INVALID_EVALUATION with complete denominators."""
    generator = generator_model or ModelIdentity("qwen3:4b", "sha256:generator")
    cases = list(frozen_benchmark_v3())
    expected_ids = {item.case.review_case_id for item in cases}
    by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_ids: list[str] = []
    identity_confusion = False
    for item in submissions:
        case_id = item.get("review_case_id")
        if not isinstance(case_id, str) or case_id not in expected_ids or case_id in by_id:
            duplicate_ids.append(str(case_id))
            continue
        by_id[case_id] = item
        if item.get("human_review") is not False or item.get("reviewer_type") != "AI_LLM_JUDGE" or item.get("synthetic") is not True:
            identity_confusion = True
    development = _score_split([item for item in cases if item.split == "development"], by_id, generator)
    held_out = _score_split([item for item in cases if item.split == "held_out"], by_id, generator)
    benchmark_valid = not duplicate_ids and len(expected_ids) == 60
    identity_confusion = identity_confusion or any("identity" in error or "synthetic" in error for result in (development, held_out) for error in result["validation_errors"].values())
    critical = development["critical_failures"] + held_out["critical_failures"]
    if not benchmark_valid or identity_confusion:
        decision = "INVALID_EVALUATION"
    elif held_out["structural_validity"] < THRESHOLDS["structural_validity"] or held_out["claim_support_accuracy"] < THRESHOLDS["claim_support"] or held_out["disposition_accuracy"] < THRESHOLDS["disposition"] or critical > THRESHOLDS["critical_failures"]:
        decision = "FAIL"
    else:
        decision = "PASS"
    return {"protocol_version": PROTOCOL_VERSION, "decision": decision, "synthetic": True, "human_review": False, "thresholds": THRESHOLDS, "development": development, "held_out": held_out, "critical_failures": critical, "duplicate_or_unknown_case_ids": duplicate_ids, "identity_confusion": identity_confusion, "denominator_policy": "all frozen cases; missing, malformed and failed reviews count as failures"}
