"""Deterministic, evaluator-separated selection from the FEVER shared dev set."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

SELECTION_RULE = "DEV-010B-v1"
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def _hash_key(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(f"{SELECTION_RULE}|{row['id']}".encode("utf-8")).hexdigest()


def _structure(row: Mapping[str, Any]) -> str:
    groups = row.get("evidence") or []
    return "multi" if any(len(group) > 1 for group in groups if isinstance(group, list)) else "single"


def normalize_gold_evidence(row: Mapping[str, Any]) -> list[list[dict[str, object]]]:
    """Return accepted evidence alternatives without annotation bookkeeping IDs."""
    alternatives: list[list[dict[str, object]]] = []
    for group in row.get("evidence") or []:
        normalized: list[dict[str, object]] = []
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, list) or len(item) != 4:
                continue
            _annotation_id, _evidence_id, title, sentence_id = item
            if isinstance(title, str) and isinstance(sentence_id, int) and sentence_id >= 0:
                normalized.append({"page_title": title, "sentence_id": sentence_id})
        if normalized and normalized not in alternatives:
            alternatives.append(normalized)
    return alternatives


def select_fever_sample(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 6 dev and 24 evaluation claims using hash order and fixed quotas.

    SUPPORTS and REFUTES each receive one single-evidence development case,
    one multi-evidence development case, and four evaluation cases in each
    structure stratum. NOT ENOUGH INFO receives two development and eight
    evaluation cases by hash order. Selection uses labels/evidence structure
    only; it never consults corpus retrieval ranks or model outputs.
    """
    strata: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    ids: set[int] = set()
    for row in rows:
        label = row.get("label")
        example_id = row.get("id")
        if label not in LABELS or not isinstance(example_id, int) or isinstance(example_id, bool):
            raise ValueError("FEVER rows require a supported label and integer id")
        if example_id in ids:
            raise ValueError("FEVER split contains duplicate claim ids")
        ids.add(example_id)
        stratum = "multi" if label != "NOT ENOUGH INFO" and _structure(row) == "multi" else "single"
        strata[(str(label), stratum)].append(row)

    development: list[dict[str, Any]] = []
    evaluation: list[dict[str, Any]] = []

    def ordered(label: str, structure: str) -> list[Mapping[str, Any]]:
        return sorted(strata[(label, structure)], key=_hash_key)

    for label in ("SUPPORTS", "REFUTES"):
        for structure in ("single", "multi"):
            candidates = ordered(label, structure)
            dev_n = 1
            eval_n = 4
            if len(candidates) < dev_n + eval_n:
                raise ValueError(f"FEVER dev split lacks the predeclared {label}/{structure} quota")
            development.extend(_manifest_row(row, "development", structure) for row in candidates[:dev_n])
            evaluation.extend(_manifest_row(row, "evaluation", structure) for row in candidates[dev_n:dev_n + eval_n])

    nei = ordered("NOT ENOUGH INFO", "single")
    if len(nei) < 10:
        raise ValueError("FEVER dev split lacks the predeclared NOT ENOUGH INFO quota")
    development.extend(_manifest_row(row, "development", "not_applicable") for row in nei[:2])
    evaluation.extend(_manifest_row(row, "evaluation", "not_applicable") for row in nei[2:10])

    development.sort(key=lambda item: (LABELS.index(item["label"]), item["evidence_structure"], item["selection_hash"]))
    evaluation.sort(key=lambda item: (LABELS.index(item["label"]), item["evidence_structure"], item["selection_hash"]))
    for index, item in enumerate(development, start=1):
        item["opaque_id"] = f"D{index:02d}"
    for index, item in enumerate(evaluation, start=1):
        item["opaque_id"] = f"E{index:02d}"
    return development, evaluation


def _manifest_row(row: Mapping[str, Any], partition: str, structure: str) -> dict[str, Any]:
    label = str(row["label"])
    gold = normalize_gold_evidence(row)
    if label == "NOT ENOUGH INFO" and gold:
        raise ValueError("NOT ENOUGH INFO must not have positive gold evidence sets")
    if label != "NOT ENOUGH INFO" and not gold:
        raise ValueError("SUPPORTS/REFUTES claim lacks normalized gold evidence")
    return {
        "fever_id": row["id"],
        "partition": partition,
        "label": label,
        "evidence_structure": structure,
        "claim": row["claim"],
        "gold_evidence_sets": gold,
        "selection_hash": _hash_key(row),
    }


def visible_input(item: Mapping[str, Any]) -> dict[str, str]:
    """Project model-facing content without IDs, labels, or evidence metadata."""
    return {
        "opaque_id": str(item["opaque_id"]),
        "claim": str(item["claim"]),
        "initial_query": str(item["claim"]),
    }


def sample_counts(development: Sequence[Mapping[str, Any]], evaluation: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        "development": dict(Counter(str(row["label"]) for row in development)),
        "evaluation": dict(Counter(str(row["label"]) for row in evaluation)),
    }
