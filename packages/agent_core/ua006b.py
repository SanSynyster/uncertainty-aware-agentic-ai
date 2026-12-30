"""Population selection and frozen scheduling for the UA-006B reader confirmation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .ua003f_ua004a import (
    PINNED_DATASET_REVISION,
    PINNED_DATASET_SHA256,
    _case_titles,
    collect_historical_hotpot_population,
)


def _sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def ua004d_selected_ids(protocol_path: Path) -> list[str]:
    """Read only question identities from the completed UA-004D protocol."""
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    groups = payload["dataset"]["selected_source_ids"]
    ids = [str(qid) for key in ("bridge", "comparison") for qid in groups[key]]
    if len(ids) != 800 or len(set(ids)) != 800:
        raise ValueError("UA-004D confirmation protocol must contain 800 unique question identities")
    return ids


def build_exposure_manifest(dataset_rows: Sequence[Mapping[str, Any]], repository_root: Path,
                            ua004d_protocol: Path) -> dict[str, Any]:
    """Extend scanned historical identities with the 800-question confirmation."""
    collected = collect_historical_hotpot_population(repository_root, dataset_rows)
    rows_by_id = {str(row["id"]): row for row in dataset_rows}
    sources: dict[str, set[str]] = {qid: set(values) for qid, values in collected["id_sources"].items()}
    explicit_ids = ua004d_selected_ids(ua004d_protocol)
    for qid in explicit_ids:
        if qid not in rows_by_id:
            raise ValueError(f"UA-004D exposed question does not resolve in pinned dataset: {qid}")
        sources.setdefault(qid, set()).add(str(ua004d_protocol.relative_to(repository_root)))
    titles_by_id = {qid: _case_titles(rows_by_id[qid]) for qid in sources}
    title_ids: dict[str, set[str]] = defaultdict(set)
    for qid, titles in titles_by_id.items():
        for title in titles:
            title_ids[title].add(qid)
    manifest: dict[str, Any] = {
        "schema_version": "ua006b-historical-exposure-v1",
        "dataset_revision": PINNED_DATASET_REVISION,
        "dataset_sha256": PINNED_DATASET_SHA256,
        "unique_question_id_count": len(sources),
        "question_ids": sorted(sources),
        "id_sources": {qid: sorted(values) for qid, values in sorted(sources.items())},
        "normalized_source_titles": sorted(title_ids),
        "title_question_ids": {title: sorted(qids) for title, qids in sorted(title_ids.items())},
        "ua004d_question_count_added_or_attributed": len(explicit_ids),
        "exposure_collector_files": collected["files_scanned"],
        "note": "Identity-only exclusion manifest. Reserved population outcomes are not read.",
    }
    manifest["manifest_sha256"] = _sha256_json(manifest)
    return manifest


def select_confirmation_population(dataset_rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any],
                                   *, seed: str, per_type: int = 100) -> dict[str, Any]:
    """Select balanced hash-ordered cases with no historical ID or title overlap."""
    excluded_ids = set(str(qid) for qid in manifest["question_ids"])
    excluded_titles = set(str(title) for title in manifest["normalized_source_titles"])
    title_overlap = {str(row["id"]) for row in dataset_rows if str(row["id"]) not in excluded_ids
        and bool(_case_titles(row) & excluded_titles)}
    selected: dict[str, list[Mapping[str, Any]]] = {}
    eligible_counts: dict[str, int] = {}
    for kind in ("bridge", "comparison"):
        eligible = [row for row in dataset_rows if str(row["type"]) == kind
            and str(row["id"]) not in excluded_ids and str(row["id"]) not in title_overlap]
        eligible_counts[kind] = len(eligible)
        eligible.sort(key=lambda row: (hashlib.sha256(f"{seed}|{row['id']}".encode()).hexdigest(),
                                       str(row["id"])))
        if len(eligible) < per_type:
            raise ValueError(f"Only {len(eligible)} eligible {kind} cases remain; need {per_type}")
        selected[kind] = eligible[:per_type]
    all_selected = [row for kind in ("bridge", "comparison") for row in selected[kind]]
    selected_ids = [str(row["id"]) for row in all_selected]
    if len(selected_ids) != per_type * 2 or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Fresh confirmation selection is not unique and balanced")
    if set(selected_ids) & excluded_ids:
        raise ValueError("Fresh confirmation contains a historically exposed question ID")
    selected_titles = {title for row in all_selected for title in _case_titles(row)}
    if selected_titles & excluded_titles:
        raise ValueError("Fresh confirmation overlaps a historical normalized source title")

    # Connected groups are transitive across all normalized source-document titles.
    parent = list(range(len(all_selected)))
    def find(index: int) -> int:
        if parent[index] != index:
            parent[index] = find(parent[index])
        return parent[index]
    title_first: dict[str, int] = {}
    for index, row in enumerate(all_selected):
        for title in _case_titles(row):
            if title in title_first:
                left, right = find(index), find(title_first[title])
                if left != right:
                    parent[right] = left
            else:
                title_first[title] = index
    roots = [find(index) for index in range(len(all_selected))]
    labels: dict[int, list[str]] = defaultdict(list)
    for index, root in enumerate(roots):
        labels[root].append(selected_ids[index])
    group_by_id = {qid: _sha256_json(sorted(ids))[:20] for ids in labels.values() for qid in ids}
    return {
        "schema_version": "ua006b-reader-confirmation-population-v1",
        "seed": seed,
        "selection_rule": "Within question type, exclude all historical IDs and rows with any historical normalized source-title overlap; sort by SHA-256(seed|question_id).",
        "balanced_question_types": {"bridge": per_type, "comparison": per_type},
        "eligible_counts_after_exclusion": eligible_counts,
        "excluded_historical_ids": sorted(excluded_ids),
        "additional_rows_excluded_by_historical_title": sorted(title_overlap - excluded_ids),
        "selected": [{"question_id": str(row["id"]), "question_type": str(row["type"]),
            "source_document_group": group_by_id[str(row["id"])],
            "question_sha256": hashlib.sha256(str(row["question"]).encode()).hexdigest()}
            for row in all_selected],
        "selected_count": len(all_selected),
        "question_type_counts": {"bridge": per_type, "comparison": per_type},
        "historical_id_overlap_count": 0,
        "historical_title_overlap_count": 0,
    }


def preselect_human_review_ids(selected: Sequence[Mapping[str, Any]], *, seed: str,
                               per_type: int = 50) -> list[str]:
    result: list[str] = []
    for kind in ("bridge", "comparison"):
        eligible = [str(row["question_id"]) for row in selected if row["question_type"] == kind]
        ordered = sorted(eligible, key=lambda qid: hashlib.sha256(f"{seed}|human-review|{qid}".encode()).hexdigest())
        if len(ordered) < per_type:
            raise ValueError(f"Need at least {per_type} preselected review questions for {kind}")
        result.extend(ordered[:per_type])
    return result


def four_block_schedule(selected: Sequence[Mapping[str, Any]], *, seed: str) -> list[dict[str, str]]:
    """Alternate 4B and 8B in two type-balanced blocks while minimizing reloads."""
    blocks: list[list[str]] = [[], []]
    for kind in ("bridge", "comparison"):
        matching = [str(row["question_id"]) for row in selected if row["question_type"] == kind]
        matching.sort(key=lambda qid: hashlib.sha256(f"{seed}|reader-block|{qid}".encode()).hexdigest())
        if len(matching) != 100:
            raise ValueError(f"UA-006B schedule needs 100 {kind} questions")
        blocks[0].extend(matching[:50])
        blocks[1].extend(matching[50:])
    if len(selected) != 200:
        raise ValueError("UA-006B frozen schedule requires exactly 200 questions")
    schedule: list[dict[str, str]] = []
    for block_index, block in enumerate(blocks, 1):
        block = sorted(block, key=lambda qid: hashlib.sha256(f"{seed}|order|{qid}".encode()).hexdigest())
        schedule.extend({"question_id": qid, "condition": "A_4b_prompt_a_eight",
            "block": f"{block_index}a_4b"} for qid in block)
        for qid in block:
            schedule.append({"question_id": qid, "condition": "B_8b_direct_five", "block": f"{block_index}b_8b"})
            schedule.append({"question_id": qid, "condition": "C_8b_direct_eight", "block": f"{block_index}b_8b"})
    return schedule


def validate_resume_records(expected: Mapping[str, Mapping[str, Any]], records: Sequence[Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for record in records:
        assignment_id = str(record.get("assignment_id", ""))
        if assignment_id in seen or assignment_id not in expected:
            raise ValueError(f"UA-006B ledger has duplicate or unexpected assignment: {assignment_id}")
        seen.add(assignment_id)
        spec = expected[assignment_id]
        for key in ("question_id", "condition", "prompt_sha256", "schema_sha256", "model_digest", "evidence_sha256"):
            if record.get(key) != spec.get(key):
                raise ValueError(f"UA-006B resume identity mismatch for {assignment_id}: {key}")
