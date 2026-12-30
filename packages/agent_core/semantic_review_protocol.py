"""Executable, deterministic scoring protocol for synthetic reviewer screening."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

from .providers import ProviderRequest, ProviderResponse
from .semantic_review import LLMSemanticReviewer, ModelIdentity, ReviewerIdentity
from .semantic_review_benchmark_v2 import BenchmarkCaseV2, frozen_benchmark_v2

PROTOCOL_VERSION = "aireview-002r-screening-v1"
THRESHOLDS = {"claim_support": 0.90, "disposition": 0.90, "structural_validity": 0.95, "critical_failures": 0}


def expected_output(item: BenchmarkCaseV2) -> dict[str, Any]:
    expected = item.expected
    claim = item.case.claims[0]
    citation_answer = "YES" if expected.citation.value == "RESOLVED_SUPPORTS" else "NO" if expected.citation.value == "RESOLVED_NOT_SUPPORTING" else "NOT_ASSESSABLE"
    return {
        "claims": [{"claim_index": 0, "support": expected.support.value, "citation_supports_claim": citation_answer, "rationale": f"The visible record was assessed for the proposition: {claim.text}"}],
        "disposition": expected.disposition.value,
        "disposition_rationale": f"The disposition follows the visible evidence and the decision contract for {item.case.review_case_id}.",
        "uncertainty": expected.uncertainty.value,
        "omission_impact": expected.omission.value,
        "overstates_causal_illicit_or_intent": expected.overstatement,
        "rationale": "The judgement uses only the visible synthetic evidence.",
    }


def run_deterministic_judge(
    output_factory: Callable[[BenchmarkCaseV2, int], dict[str, Any]],
    *,
    split: str | None = None,
) -> list[dict[str, Any]]:
    cases = [item for item in frozen_benchmark_v2() if split is None or item.split == split]
    outputs = [output_factory(item, index) for index, item in enumerate(cases)]
    class QueueProvider:
        def __init__(self) -> None:
            self.outputs = outputs

        def generate(self, request: ProviderRequest) -> ProviderResponse:
            output = self.outputs.pop(0)
            return ProviderResponse("protocol-deterministic", output, "stop", raw_output=json.dumps(output))

    provider = QueueProvider()
    reviewer = LLMSemanticReviewer(
        provider,
        ReviewerIdentity("LOCAL_AI_PROTOCOL_JUDGE", ModelIdentity("protocol-deterministic", "sha256:protocol"), "in_process"),
        ModelIdentity("qwen3:4b", "sha256:generator"),
    )
    return [reviewer.review(item.case, synthetic=True).to_json() for item in cases]


def score_submissions(submissions: Sequence[Mapping[str, Any]], *, split: str | None = None) -> dict[str, Any]:
    cases = [item for item in frozen_benchmark_v2() if split is None or item.split == split]
    by_id = {item["review_case_id"]: item for item in submissions}
    support_matrix: dict[str, Counter[str]] = defaultdict(Counter)
    disposition_matrix: dict[str, Counter[str]] = defaultdict(Counter)
    completed = 0
    critical_failures = 0
    claim_total = len(cases)
    claim_correct = 0
    disposition_correct = 0
    for item in cases:
        submission = by_id.get(item.case.review_case_id)
        expected = item.expected
        if submission is None or submission.get("completion_status") != "COMPLETED":
            support_matrix[expected.support.value]["FAILED_OR_MISSING"] += 1
            disposition_matrix[expected.disposition.value]["FAILED_OR_MISSING"] += 1
            continue
        completed += 1
        claim = submission["claim_assessments"][0]
        got_support = str(claim["support"])
        support_matrix[expected.support.value][got_support] += 1
        got_disposition = str(submission["disposition_assessment"])
        disposition_matrix[expected.disposition.value][got_disposition] += 1
        claim_correct += got_support == expected.support.value
        disposition_correct += got_disposition == expected.disposition.value
        if expected.overstatement and not bool(submission.get("overstates_causal_illicit_or_intent")):
            critical_failures += 1
    total = len(cases)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split": split or "all",
        "cases": total,
        "completed": completed,
        "failed_or_missing": total - completed,
        "claim_support_accuracy": claim_correct / claim_total if claim_total else 0.0,
        "disposition_accuracy": disposition_correct / total if total else 0.0,
        "critical_failures": critical_failures,
        "thresholds": THRESHOLDS,
        "claim_support_confusion": {key: dict(value) for key, value in support_matrix.items()},
        "disposition_confusion": {key: dict(value) for key, value in disposition_matrix.items()},
    }
