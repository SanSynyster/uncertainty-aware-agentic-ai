"""Validation and scoring primitives for the UA-006B/UA-008A human review."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

CORRECTNESS = (
    "correct",
    "partially correct",
    "incorrect",
    "genuinely unanswerable",
    "reference answer incorrect or ambiguous",
)
USABLE_FINAL_CORRECTNESS = ("correct", "partially correct", "incorrect")
RESPONSIVENESS = ("directly responsive", "partially responsive", "nonresponsive", "unclear")
REFERENCE_STATUS = (
    "valid",
    "potential reference problem",
    "confirmed reference problem",
    "unresolved disagreement",
    "genuinely unanswerable",
)
REFERENCE_ADJUDICATION = (
    "valid",
    "corrected reference",
    "confirmed reference error",
    "unresolved disagreement",
    "genuinely unanswerable",
)
GROUNDING = ("fully supported", "partially supported", "unsupported", "contradicted", "unclear", "unresolved")
ANSWERABILITY = (
    "answerable from visible evidence",
    "partially answerable from visible evidence",
    "not answerable from visible evidence",
    "unclear",
    "genuinely unanswerable",
)
ERROR_STATUS = ("pending", "confirmed", "not confirmed", "unresolved")
TAXONOMY = {
    "incorrect binary or comparison verdict": "incorrect_binary_or_comparison_verdict",
    "incorrect relationship or entity": "incorrect_relationship_or_entity",
    "incomplete multi-hop reasoning": "incomplete_multi_hop_reasoning",
    "formatting or answer specificity only": "formatting_or_answer_specificity_only",
    "reference ambiguity or error": "reference_ambiguity_or_error",
    "missing necessary evidence": "missing_necessary_evidence",
    "other or unclear": "other_or_unclear",
}


def normalize_rating(value: Any, allowed: Sequence[str], *, file: str, record_id: str, field: str) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{file}: record {record_id}: {field} must be text or blank")
    normalized = " ".join(value.split()).casefold()
    options = {" ".join(option.split()).casefold(): option for option in allowed}
    if normalized not in options:
        raise ValueError(f"{file}: record {record_id}: {field} has unknown value {value!r}; allowed: {', '.join(allowed)}")
    return options[normalized]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def identity_digest(row: Mapping[str, Any], fields: Sequence[str]) -> str:
    identity = {key: row.get(key) for key in fields}
    return hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()


def build_identity_manifest(packet_specs: Mapping[str, tuple[Path, Sequence[str]]]) -> dict[str, Any]:
    manifest: dict[str, Any] = {"schema_version": "ua008a-review-identities-v1", "classification": "PRIVATE_COORDINATOR_MATERIAL", "packets": {}}
    for name, (path, fields) in packet_specs.items():
        rows = read_jsonl(path)
        id_field = ("error_review_id" if name == "original_error_tags" else
            "correctness_record_id" if name == "correctness_adjudications" else
            "adjudication_id" if name in {"reference_adjudications", "supplement_reference_adjudications"} else "review_id")
        manifest["packets"][name] = {
            "file_name": path.name,
            "id_field": id_field,
            "identity_fields": list(fields),
            "identities": {str(row[id_field]): identity_digest(row, fields) for row in rows},
        }
    return manifest


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot read valid JSONL: {exc}") from exc


def validate_records(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    expected: Mapping[str, tuple[Sequence[str], str]],
    *,
    id_field: str = "review_id",
    rating_fields: Mapping[str, Sequence[str]] | None = None,
    tag_field: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    for index, source in enumerate(rows, 1):
        row = dict(source)
        record_id = str(row.get(id_field, ""))
        if not record_id:
            errors.append(f"{path}: row {index}: missing {id_field}")
            continue
        if record_id not in expected:
            errors.append(f"{path}: record {record_id}: unknown {id_field}")
            continue
        if record_id in by_id:
            errors.append(f"{path}: record {record_id}: duplicate {id_field}")
            continue
        if identity_digest(row, list(expected[record_id][0])) != expected[record_id][1]:
            errors.append(f"{path}: record {record_id}: frozen identity fields changed")
        for field, allowed in (rating_fields or {}).items():
            try:
                row[field] = normalize_rating(row.get(field, ""), allowed, file=str(path), record_id=record_id, field=field)
            except ValueError as exc:
                errors.append(str(exc))
        if tag_field:
            tags = row.get(tag_field, [])
            if not isinstance(tags, list):
                errors.append(f"{path}: record {record_id}: {tag_field} must be a list")
                tags = []
            normalized_tags: list[str] = []
            seen_tags: set[str] = set()
            allowed_tags = {" ".join(slug.split()).casefold(): slug for slug in TAXONOMY.values()}
            for tag in tags:
                if not isinstance(tag, str):
                    errors.append(f"{path}: record {record_id}: invalid non-text tag {tag!r}")
                    continue
                key = " ".join(tag.split()).casefold()
                if key not in allowed_tags:
                    errors.append(f"{path}: record {record_id}: unknown error tag {tag!r}")
                    continue
                canonical_tag = allowed_tags[key]
                if canonical_tag in seen_tags:
                    errors.append(f"{path}: record {record_id}: duplicate error tag {tag!r}")
                    continue
                seen_tags.add(canonical_tag)
                normalized_tags.append(canonical_tag)
            row[tag_field] = normalized_tags
            status = row.get("rating_status", "")
            try:
                row["rating_status"] = normalize_rating(status, ERROR_STATUS, file=str(path), record_id=record_id, field="rating_status")
            except ValueError as exc:
                errors.append(str(exc))
            if row.get("rating_status") == "confirmed" and not str(row.get("evidence_based_explanation", "")).strip():
                errors.append(f"{path}: record {record_id}: confirmed error tags require evidence_based_explanation")
            if row.get("rating_status") == "confirmed" and not normalized_tags:
                errors.append(f"{path}: record {record_id}: confirmed error status requires at least one allowed error tag")
            if normalized_tags and row.get("rating_status") not in {"confirmed", "not confirmed", "unresolved"}:
                errors.append(f"{path}: record {record_id}: tags require confirmed, not confirmed, or unresolved rating_status")
        by_id[record_id] = row
    missing = sorted(set(expected) - set(by_id))
    for record_id in missing:
        errors.append(f"{path}: missing expected record {record_id} (blank fields are valid; omitted records are not)")
    return [by_id[key] for key in expected if key in by_id], errors


def agreement(rows: Sequence[tuple[str, str]], *, binary_correctness: bool = False) -> dict[str, Any]:
    matched = [(a, b) for a, b in rows if a and b]
    n = len(matched)
    if not n:
        return {"matched_records": 0, "excluded_records": len(rows), "percent_agreement": None, "cohen_kappa": None, "kappa_status": "undefined: no matched ratings"}
    mapped = [(("correct" if a == "correct" else "incorrect"), ("correct" if b == "correct" else "incorrect")) for a, b in matched] if binary_correctness else matched
    observed = sum(a == b for a, b in mapped) / n
    levels = {value for pair in mapped for value in pair}
    pa = {v: sum(a == v for a, _ in mapped) / n for v in levels}
    pb = {v: sum(b == v for _, b in mapped) / n for v in levels}
    expected = sum(pa[v] * pb[v] for v in levels)
    if abs(1.0 - expected) < 1e-12:
        kappa = None
        status = "undefined: expected agreement equals one"
    else:
        kappa = (observed - expected) / (1.0 - expected)
        status = "defined"
    return {"matched_records": n, "excluded_records": len(rows) - n,
        "percent_agreement": observed, "cohen_kappa": kappa, "kappa_status": status}


def assessment_state(expected: int, completed: int, automatic: int, invalid: bool = False) -> dict[str, Any]:
    missing = max(0, expected - completed - automatic)
    state = "invalid" if invalid else "completed" if missing == 0 else "pending" if completed == 0 else "in progress"
    return {"status": state, "expected": expected, "completed": completed, "missing": missing, "automatically_resolved": automatic}


def operational_correctness(accepted: bool, rating: str, *, record_id: str) -> int | None:
    """Return endpoint success; unavailable assignments are automatic failures."""
    if not accepted:
        if rating:
            raise ValueError(f"record {record_id}: unavailable answer is an automatic failure and must not have a human correctness rating")
        return 0
    if not rating or rating in {"genuinely unanswerable", "reference answer incorrect or ambiguous"}:
        return None
    if rating not in CORRECTNESS:
        raise ValueError(f"record {record_id}: invalid normalized correctness rating {rating!r}")
    return int(rating == "correct")


def grouped_bootstrap_difference(
    rows: Sequence[tuple[str, float]], *, resamples: int = 10_000, seed: int = 66_006,
) -> dict[str, Any]:
    if not rows:
        return {"estimate": None, "interval": None, "resamples": resamples, "seed": seed}
    groups: dict[str, list[float]] = defaultdict(list)
    for group, difference in rows:
        groups[group].append(float(difference))
    keys = sorted(groups)
    observed = sum(x for _, x in rows) / len(rows)
    import numpy as np
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(resamples):
        selected = rng.choice(keys, size=len(keys), replace=True)
        values = [value for key in selected for value in groups[key]]
        samples.append(sum(values) / len(values))
    lo, hi = np.quantile(samples, [.025, .975])
    return {"estimate": observed, "interval": [float(lo), float(hi)], "resamples": resamples, "seed": seed,
        "unit": "connected source-document group; fixed observed ratings"}
