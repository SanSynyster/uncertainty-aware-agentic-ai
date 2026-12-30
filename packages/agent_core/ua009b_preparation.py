"""Deterministic, label-blind preparation for the frozen UA-009B evaluation."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .entity_retrieval import PooledCorpus, normalize_entity_title
from .evidence_context import format_source_sentence
from .retrieval_bm25 import tokenize
from .ua009b_support import CanonicalSupportMapper

UA009B_POPULATION_SALT = "ua009b-fresh-matched-end-to-end-400-60-v1"
UA009B_BACKGROUND_SALT = "ua009b-background-contexts-3540-v1"
UA009B_TOTAL_CONTEXTS = 4_000
UA009B_EVALUATION_CONTEXTS = 460
UA009B_BACKGROUND_CONTEXTS = 3_540


def canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _source_title_keys(row: Mapping[str, Any]) -> set[str]:
    context = row.get("context") or {}
    return {str(title).casefold().strip() for title in (context.get("title") or [])}


def connected_source_document_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Use UA-007D's transitive title-sharing connected-component procedure."""
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first: dict[str, int] = {}
    for index, row in enumerate(rows):
        for title in _source_title_keys(row):
            if title in first:
                left, right = find(index), find(first[title])
                if left != right:
                    parent[right] = left
            else:
                first[title] = index
    members: dict[int, list[str]] = defaultdict(list)
    for index, row in enumerate(rows):
        members[find(index)].append(str(row["id"]))
    return {question_id: canonical_json_sha256(sorted(ids))[:20]
        for ids in members.values() for question_id in ids}


def build_exposure_inventory(
    rows: Sequence[Mapping[str, Any]], *,
    prior_exposure: Mapping[str, Any],
    ua007d_population: Mapping[str, Any],
    reserved_ids: set[str],
    reserved_title_keys: set[str],
) -> dict[str, Any]:
    """Add only UA-007D's selected 400 outcomes to the prior executed inventory.

    The UA-007D eligibility ledger is intentionally not interpreted as exposure.
    UA-009A's fictional demonstration has no HotpotQA validation question IDs.
    """
    by_id = {str(row["id"]): row for row in rows}
    prior_ids = {str(value) for value in prior_exposure.get("question_ids", [])}
    selected = [str(value) for value in ua007d_population.get("selected_question_ids", [])]
    if len(selected) != 400 or len(set(selected)) != 400:
        raise ValueError("UA-007D's selected evaluation population must contain 400 unique identities")
    missing = (prior_ids | set(selected) | reserved_ids) - set(by_id)
    if missing:
        raise ValueError(f"Exposure identities do not resolve in the pinned dataset: {sorted(missing)[:5]}")
    historical_ids = prior_ids | set(selected)
    historical_titles = {str(value) for value in prior_exposure.get("normalized_source_titles", [])}
    for question_id in selected:
        historical_titles.update(_source_title_keys(by_id[question_id]))
    if len(prior_ids) != int(prior_exposure.get("unique_question_id_count", -1)):
        raise ValueError("Prior exposure manifest question count is inconsistent")
    payload = {
        "schema_version": "ua009b-historical-exposure-v1",
        "dataset_revision": prior_exposure.get("dataset_revision"),
        "prior_executed_question_id_count": len(prior_ids),
        "ua007d_selected_executed_question_count": len(selected),
        "executed_question_id_count": len(historical_ids),
        "executed_normalized_source_title_count": len(historical_titles),
        "reserved_question_id_count": len(reserved_ids),
        "reserved_normalized_source_title_count": len(reserved_title_keys),
        "prior_executed_reserved_id_overlap_count": len(prior_ids & reserved_ids),
        "prior_executed_reserved_title_overlap_count": len(
            set(str(value) for value in prior_exposure.get("normalized_source_titles", [])) & reserved_title_keys),
        "executed_question_ids": sorted(historical_ids),
        "executed_normalized_source_titles": sorted(historical_titles),
        "reserved_question_ids": sorted(reserved_ids),
        "reserved_normalized_source_titles": sorted(reserved_title_keys),
        "source_manifests": [
            "experiments/configs/ua007d_historical_exposure_v1.json (prior executed populations through UA-007C)",
            "experiments/configs/ua007d_population_manifest_v1.json:selected_question_ids and selected title keys only",
            "UA-009A fictional demonstration (no pinned HotpotQA question identities)",
        ],
        "ua007d_eligibility_ledger_rows_treated_as_exposure": 0,
        "ua007d_eligibility_ledger_rows_not_treated_as_exposure": int(
            ua007d_population.get("dataset_row_count", 0)) - len(selected),
        "reserved_outcomes_accessed": False,
    }
    payload["manifest_sha256"] = canonical_json_sha256(payload)
    return payload


def select_fresh_population(
    rows: Sequence[Mapping[str, Any]], exposure: Mapping[str, Any], *,
    salt: str = UA009B_POPULATION_SALT,
) -> dict[str, Any]:
    """Select 400 bridge and 60 comparison questions using identities only."""
    historical_ids = set(str(item) for item in exposure["executed_question_ids"])
    historical_titles = set(str(item) for item in exposure["executed_normalized_source_titles"])
    reserved_ids = set(str(item) for item in exposure["reserved_question_ids"])
    reserved_titles = set(str(item) for item in exposure["reserved_normalized_source_titles"])
    excluded_ids = historical_ids | reserved_ids
    excluded_titles = historical_titles | reserved_titles
    eligible: dict[str, list[Mapping[str, Any]]] = {}
    counts = {"bridge": 400, "comparison": 60}
    selected: list[Mapping[str, Any]] = []
    overlap_ids: set[str] = set()
    by_type_eligible: dict[str, int] = {}
    for kind, count in counts.items():
        type_rows = [row for row in rows if str(row.get("type")) == kind]
        overlaps = {str(row["id"]) for row in type_rows
            if str(row["id"]) not in excluded_ids and _source_title_keys(row) & excluded_titles}
        overlap_ids.update(overlaps)
        candidates = [row for row in type_rows if str(row["id"]) not in excluded_ids
            and str(row["id"]) not in overlaps]
        candidates.sort(key=lambda row: (hashlib.sha256(f"{salt}|{row['id']}".encode()).hexdigest(),
            str(row["id"])))
        if len(candidates) < count:
            raise ValueError(f"Only {len(candidates)} eligible {kind} questions remain; need {count}")
        eligible[kind] = candidates
        by_type_eligible[kind] = len(candidates)
        selected.extend(candidates[:count])
    groups = connected_source_document_groups(selected)
    selected_records = []
    for row in selected:
        question_id = str(row["id"])
        selected_records.append({
            "question_id": question_id,
            "question_type": str(row["type"]),
            "source_document_group": groups[question_id],
            "source_document_identities": sorted(_source_title_keys(row)),
            "question_sha256": hashlib.sha256(str(row["question"]).encode("utf-8")).hexdigest(),
            "selection_hash": hashlib.sha256(f"{salt}|{question_id}".encode()).hexdigest(),
        })
    selected_ids = {str(row["id"]) for row in selected}
    selected_title_keys = set().union(*(_source_title_keys(row) for row in selected))
    if selected_ids & excluded_ids or selected_title_keys & excluded_titles:
        raise ValueError("Fresh population overlaps historical or reserved IDs/source titles")
    payload: dict[str, Any] = {
        "schema_version": "ua009b-population-manifest-v1",
        "dataset_revision": exposure["dataset_revision"],
        "selection_salt": salt,
        "selection_rule": "Within type, exclude historical/reserved question IDs and any historical/reserved normalized source-title overlap; select ascending SHA-256(salt|question_id). No outcomes or support labels are used.",
        "eligible_counts_after_all_exclusions": by_type_eligible,
        "target_counts": counts,
        "selected_count": len(selected_records),
        "selected_question_type_counts": counts,
        "connected_source_document_group_count": len(set(groups.values())),
        "connected_source_document_group_count_by_type": {
            kind: len({groups[str(row["id"])] for row in selected if str(row["type"]) == kind})
            for kind in counts
        },
        "historical_id_overlap_count": 0,
        "reserved_id_overlap_count": 0,
        "historical_or_reserved_title_overlap_count": 0,
        "title_overlap_rows_excluded": len(overlap_ids),
        "selected": selected_records,
    }
    payload["population_manifest_sha256"] = canonical_json_sha256(payload)
    return payload


def select_background_contexts(
    rows: Sequence[Mapping[str, Any]], selected_ids: set[str], reserved_ids: set[str],
    reserved_title_keys: set[str], *, count: int = UA009B_BACKGROUND_CONTEXTS,
    salt: str = UA009B_BACKGROUND_SALT,
) -> list[Mapping[str, Any]]:
    """Select complete contexts, rejecting any that contain reserved source titles."""
    candidates = []
    for row in rows:
        if str(row["id"]) in selected_ids | reserved_ids:
            continue
        titles = (row.get("context") or {}).get("title") or []
        if not titles or any(not str(title).strip() or not normalize_entity_title(title) for title in titles):
            continue
        if any(str(title).casefold().strip() in reserved_title_keys for title in titles):
            continue
        candidates.append(row)
    candidates.sort(key=lambda row: (hashlib.sha256(f"{salt}|{row['id']}".encode()).hexdigest(),
        str(row["id"])))
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} complete non-reserved background contexts remain; need {count}")
    return candidates[:count]


def _content_key(value: object) -> str:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(tokenize(normalized))


def _canonical_passage_id(title: str, content_key: str) -> str:
    raw = f"ua009b-exact-title-content-v1\0{title}\0{content_key}".encode("utf-8")
    return "p_" + hashlib.sha256(raw).hexdigest()[:24]


def _document_id(title: str) -> str:
    return "d_" + hashlib.sha256(f"ua009b-exact-title-v1\0{title}".encode()).hexdigest()[:24]


def build_shared_corpus(
    evaluation_rows: Sequence[Mapping[str, Any]],
    background_rows: Sequence[Mapping[str, Any]],
    *, dataset_revision: str,
) -> tuple[PooledCorpus, dict[str, Any]]:
    """Build canonical records from full contexts, independent of support labels.

    Exact source-title identity participates in canonical IDs to prevent normalized
    case/punctuation collisions from merging distinct documents.
    """
    context_rows = [*evaluation_rows, *background_rows]
    context_ids = [str(row["id"]) for row in context_rows]
    if len(context_ids) != 4_000 or len(set(context_ids)) != 4_000:
        raise ValueError("UA-009B corpus requires exactly 4,000 distinct selected contexts")
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    history: dict[str, set[str]] = defaultdict(set)
    raw_sentence_entries = tokenless_entries = 0
    tokenless_unique: set[tuple[str, str]] = set()
    title_variants: dict[str, set[str]] = defaultdict(set)
    for row in context_rows:
        context = row.get("context") or {}
        for title_value, sentences in zip(context.get("title") or [], context.get("sentences") or [], strict=True):
            title = " ".join(str(title_value).split())
            title_key = normalize_entity_title(title)
            if not title or not title_key:
                raise ValueError(f"Blank source title in context {row['id']}")
            title_variants[title_key].add(title)
            for sentence_index, sentence_value in enumerate(sentences or []):
                raw_sentence_entries += 1
                sentence = " ".join(str(sentence_value).split())
                key = _content_key(sentence)
                if not key:
                    tokenless_entries += 1
                    tokenless_unique.add((title, sentence))
                    continue
                identity = (title, key)
                passage_id = _canonical_passage_id(title, key)
                record = unique.setdefault(identity, {
                    "id": passage_id,
                    "canonical_passage_id": passage_id,
                    "source_document_id": _document_id(title),
                    "source_title": title,
                    "source_title_key": title_key,
                    "content": sentence,
                    "text": format_source_sentence(title, sentence),
                    "content_sha256": hashlib.sha256(sentence.encode("utf-8")).hexdigest(),
                    "source_question_ids": [],
                    "historical_passage_ids": [],
                })
                if record["id"] != passage_id or record["source_document_id"] != _document_id(title):
                    raise ValueError("Canonical title/passage identity collision")
                qid = str(row["id"])
                if qid not in record["source_question_ids"]:
                    record["source_question_ids"].append(qid)
                old_identity = f"{title}::sentence:{sentence_index}"
                history[old_identity].add(passage_id)
                if old_identity not in record["historical_passage_ids"]:
                    record["historical_passage_ids"].append(old_identity)
    records = tuple(sorted(unique.values(), key=lambda item: item["id"]))
    for record in records:
        record["source_question_ids"].sort()
        record["historical_passage_ids"].sort()
    catalogue: dict[str, set[str]] = defaultdict(set)
    passage_map: dict[tuple[str, str], str] = {}
    for record in records:
        catalogue[str(record["source_title_key"])].add(str(record["source_title"]))
        passage_map[(str(record["source_title_key"]), _content_key(record["content"]))] = str(record["id"])
    title_catalogue = tuple({
        "title_key": key,
        "canonical_title": sorted(variants)[0],
        "title_aliases": "\u241f".join(sorted(variants)),
    } for key, variants in sorted(catalogue.items()))
    corpus_payload = "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")) for record in records) + "\n"
    corpus_sha = hashlib.sha256(corpus_payload.encode("utf-8")).hexdigest()
    result = PooledCorpus(records, title_catalogue,
        {key: tuple(sorted(values)) for key, values in sorted(history.items())},
        passage_map, corpus_sha, {})
    raw_tokenizable = raw_sentence_entries - tokenless_entries
    stats: dict[str, Any] = {
        "schema_version": "ua009b-corpus-manifest-v1",
        "dataset_revision": dataset_revision,
        "context_count": len(context_rows),
        "evaluation_context_count": len(evaluation_rows),
        "background_context_count": len(background_rows),
        "raw_sentence_entries": raw_sentence_entries,
        "omitted_tokenless_entries": tokenless_entries,
        "unique_omitted_tokenless_entries": len(tokenless_unique),
        "true_duplicate_tokenizable_entries": raw_tokenizable - len(records),
        "tokenizable_sentence_entries": raw_tokenizable,
        "deduplication_rate_among_tokenizable_entries": (raw_tokenizable - len(records)) / raw_tokenizable
            if raw_tokenizable else 0.0,
        "retained_canonical_passages": len(records),
        "unique_exact_source_titles": len({_document_id(title) for values in title_variants.values() for title in values}),
        "normalized_title_keys": len(title_variants),
        "normalized_title_collision_keys": sum(len(values) > 1 for values in title_variants.values()),
        "historical_identity_count": len(history),
        "corpus_sha256": corpus_sha,
        "corpus_serialized_bytes": len(corpus_payload.encode("utf-8")),
        "canonical_identity_version": "ua009b-exact-title-content-v1",
        "bm25_indexing": "Only canonical text and source_title fields; source title appears in formatted text and in the separately indexed source_title field, matching UA-009A/UA-007D weighting.",
    }
    return result, stats


def map_all_support(rows: Sequence[Mapping[str, Any]], corpus: PooledCorpus) -> dict[str, list[str]]:
    """Integrity-check support after construction; never used in selection/indexing."""
    mapper = CanonicalSupportMapper(corpus)
    output: dict[str, list[str]] = {}
    failures: dict[str, list[str]] = {}
    for row in rows:
        support = row.get("supporting_facts") or {}
        if len(support.get("title", [])) != len(support.get("sent_id", [])):
            raise ValueError(f"Annotated support title/sentence counts differ for {row.get('id')}")
        mapped, unmapped = mapper.map_row(row)
        output[str(row["id"])] = sorted(mapped)
        if unmapped:
            failures[str(row["id"])] = unmapped
    if failures:
        sample = next(iter(failures.items()))
        raise ValueError(f"Annotated support is not fully mapped ({len(failures)} questions); {sample[0]}: {sample[1][:3]}")
    return output


def counterbalanced_schedule(selected: Sequence[Mapping[str, Any]], *, salt: str) -> list[dict[str, Any]]:
    """Create adjacent pairs with balanced first-arm order within each question type."""
    schedule: list[dict[str, Any]] = []
    for kind in ("bridge", "comparison"):
        rows = [row for row in selected if str(row["question_type"]) == kind]
        rows.sort(key=lambda row: (hashlib.sha256(f"{salt}|pair|{row['question_id']}".encode()).hexdigest(),
            str(row["question_id"])))
        half = len(rows) // 2
        for index, row in enumerate(rows):
            first = "ordinary" if index < half else "entity_conditioned"
            second = "entity_conditioned" if first == "ordinary" else "ordinary"
            schedule.extend([
                {"ordinal": len(schedule) + 1, "pair_ordinal": index + 1, "question_id": str(row["question_id"]),
                 "question_type": kind, "policy": first},
                {"ordinal": len(schedule) + 2, "pair_ordinal": index + 1, "question_id": str(row["question_id"]),
                 "question_type": kind, "policy": second},
            ])
    return schedule
