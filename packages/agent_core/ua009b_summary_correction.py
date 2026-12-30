"""Versioned corrections for two descriptive UA-009B summary fields.

This module never changes the frozen scorer or its original output. It derives
corrected summary fields from the frozen per-assignment score records.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from .ua009b_preparation import canonical_json_sha256

_VALID = {"valid_visible_citations"}
_UNAVAILABLE = {"candidate_unavailable"}
_STRUCTURALLY_INVALID = {"structurally_invalid_candidate"}


def correct_descriptive_summary(
    original: Mapping[str, Any], score_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Correct rejection and provider-latency totals, leaving all other metrics intact.

    Validation statuses are the frozen answer-generation contract values saved
    by the scorer. Unknown values fail loudly so later contracts are not
    silently classified using this narrow correction.
    """
    corrected = deepcopy(dict(original))
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    latency: dict[tuple[str, str], float] = defaultdict(float)
    expected = {
        (kind, policy)
        for kind in ("bridge", "comparison")
        for policy in ("ordinary", "entity_conditioned")
    }
    for index, row in enumerate(score_rows):
        kind = str(row.get("question_type", ""))
        policy = str(row.get("policy", ""))
        key = (kind, policy)
        if key not in expected:
            raise ValueError(f"score row {index}: unknown question_type/policy {key!r}")
        status = row.get("candidate_validation_status")
        if status in _VALID:
            category = "valid"
        elif status in _UNAVAILABLE:
            category = "unavailable"
        elif status in _STRUCTURALLY_INVALID:
            category = "structurally_invalid"
        else:
            raise ValueError(f"score row {index}: unsupported candidate validation status {status!r}")
        counts[key][category] += 1
        value = row.get("provider_latency_seconds")
        if value is None:
            raise ValueError(f"score row {index}: provider_latency_seconds is missing")
        latency[key] += float(value)

    for kind, policy in sorted(expected):
        if sum(counts[(kind, policy)].values()) == 0:
            raise ValueError(f"no score rows for {kind}/{policy}")
        metric = corrected["by_question_type"][kind][policy]
        metric["structural_validation_rejection_count"] = counts[(kind, policy)]["structurally_invalid"]
        metric["provider_latency_seconds_total"] = latency[(kind, policy)]

    corrected["summary_sha256"] = canonical_json_sha256(
        {key: value for key, value in corrected.items() if key != "summary_sha256"}
    )
    return corrected


def corrected_status_counts(score_rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Return validation-contract counts for correction metadata and tests."""
    counts: Counter[str] = Counter()
    for index, row in enumerate(score_rows):
        status = row.get("candidate_validation_status")
        if status in _VALID:
            counts["valid"] += 1
        elif status in _UNAVAILABLE:
            counts["unavailable"] += 1
        elif status in _STRUCTURALLY_INVALID:
            counts["structurally_invalid"] += 1
        else:
            raise ValueError(f"score row {index}: unsupported candidate validation status {status!r}")
    return {label: counts[label] for label in ("valid", "unavailable", "structurally_invalid")}
