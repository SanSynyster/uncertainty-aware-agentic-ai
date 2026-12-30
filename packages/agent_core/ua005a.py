"""Paired five/eight passage answer evaluation over frozen development evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .evaluation_runner import normalize_answer, token_f1
from .evidence_context import format_source_sentence
from .ua004b_ua004c import _selection_probabilities

UA005A_SCHEMA = "ua005a-paired-answer-v1"
UA005A_SCORING_VERSION = "ua005a-lexical-answer-scoring-v3"
ANSWER_CONDITIONS = ("five_passages", "eight_passages")
POLICY_SEED = 55051


def sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL at {path}:{number}; preserving file and refusing resume") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object at {path}:{number}")
        rows.append(value)
    return rows


def _canonical_evidence_id(record_key: str) -> str:
    return f"configured_corpus:{record_key}:document:snapshot:0"


def build_development_assignments(observations_path: Path, action_outcomes_path: Path,
                                  corpus_dir: Path, source_parquet_path: Path, *,
                                  evidence_format: str = "canonical-v2") -> list[dict[str, Any]]:
    """Join saved evidence/action records; gold labels are stored outside prompt inputs."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - data-dependent CLI
        raise RuntimeError("UA-005A dataset loading requires the baseline pyarrow dependency") from exc
    observations_payload = json.loads(observations_path.read_text(encoding="utf-8"))
    observations = [row for row in observations_payload["observations"] if row.get("partition") == "development"]
    source_rows = {str(row["id"]): row for row in parquet.read_table(source_parquet_path).to_pylist()}
    action_rows = {str(row["question_id"]): row for row in read_jsonl(action_outcomes_path)
                   if int(row["additional_passage_budget"]) == 3}
    if len(observations) != 138 or len(action_rows) != 138:
        raise ValueError("UA-005A requires all 138 saved development observations and action records")
    if evidence_format not in {"canonical-v2", "historical-duplicated-prefix-v1"}:
        raise ValueError(f"Unknown UA-005A evidence format version: {evidence_format}")
    assignments: list[dict[str, Any]] = []
    for observation in observations:
        qid = str(observation["question_id"])
        source_id = str(observation["source_question_id"])
        if source_id not in source_rows or qid not in action_rows:
            raise ValueError(f"Missing source or action record for {qid}")
        source = source_rows[source_id]
        initial_items = observation["primary_result"]["evidence"]
        if len(initial_items) != 5:
            raise ValueError(f"Expected exactly five saved initial passages for {qid}")
        initial = []
        for item in initial_items:
            record_key = str(item["reference"]["record_key"])
            initial.append({"evidence_id": str(item["evidence_id"]), "record_key": record_key,
                "content": str(item["content"]), "retrieval_score": item.get("retrieval_score")})
        if len({item["evidence_id"] for item in initial}) != 5:
            raise ValueError(f"Duplicate initial evidence identity for {qid}")
        corpus_path = corpus_dir / f"{hashlib.sha256(qid.encode()).hexdigest()[:20]}.json"
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Saved corpus snapshot is missing for {qid}: {corpus_path}")
        documents = json.loads(corpus_path.read_text(encoding="utf-8"))
        documents_by_id = {str(document["id"]): document for document in documents}
        action = action_rows[qid]
        added_ids = [str(value) for value in action["additional_passage_ids"]]
        added_scores = [float(value) for value in action["additional_passage_scores"]]
        if len(added_ids) != 3 or len(added_scores) != 3 or len(set(added_ids)) != 3:
            raise ValueError(f"Expected three unique saved additional passages for {qid}")
        initial_keys = {item["record_key"] for item in initial}
        if initial_keys.intersection(added_ids):
            raise ValueError(f"Action evidence duplicates an initial passage for {qid}")
        expanded = list(initial)
        for record_key, score in zip(added_ids, added_scores, strict=True):
            if record_key not in documents_by_id:
                raise ValueError(f"Saved additional passage is absent from corpus for {qid}: {record_key}")
            document = documents_by_id[record_key]
            title = record_key.split("::sentence:", 1)[0]
            content = (f"Source: {title}. Sentence: {document['text']}" if
                evidence_format == "historical-duplicated-prefix-v1" else
                format_source_sentence(title, str(document["text"])))
            expanded.append({"evidence_id": _canonical_evidence_id(record_key), "record_key": record_key,
                "content": content, "retrieval_score": score})
        if [item["evidence_id"] for item in expanded[:5]] != [item["evidence_id"] for item in initial]:
            raise ValueError(f"Initial evidence order changed while expanding {qid}")
        support = source["supporting_facts"]
        gold_support = [f"{title}::sentence:{int(index)}" for title, index in
                        zip(support["title"], support["sent_id"], strict=True)]
        initial_ids = {item["record_key"] for item in initial}
        expanded_ids = {item["record_key"] for item in expanded}
        if not set(action["additional_passage_ids"]).issubset(expanded_ids):
            raise ValueError(f"Expanded evidence does not match saved action identities for {qid}")
        initial_support_complete = set(gold_support).issubset(initial_ids)
        if bool(action["complete_support_initial"]) != initial_support_complete:
            raise ValueError(f"Saved support status differs from initial evidence for {qid}")
        initial_hash = sha256_json(initial)
        expanded_hash = sha256_json(expanded)
        assignments.append({
            "question_id": qid, "source_question_id": source_id,
            "question": str(source["question"]), "question_type": str(source["type"]),
            "reference_answer_for_scoring_only": str(source["answer"]),
            "source_document_group": action["source_document_group"],
            "initial_evidence": initial, "expanded_evidence": expanded,
            "initial_evidence_sha256": initial_hash, "expanded_evidence_sha256": expanded_hash,
            "initial_annotated_support_complete": initial_support_complete,
            "gold_support_ids_for_scoring_only": gold_support,
            "additional_passage_ids": added_ids,
            "support_gain": int(action["additional_annotated_support_passages_recovered"]),
            "newly_complete_support": bool(action["newly_complete_support"]),
            "supported_fraction": action.get("supported_fraction"),
            "coverage_available": bool(action.get("coverage_available")),
            "fully_supported": bool(action.get("supported_fraction") == 1.0 and action.get("coverage_available")),
            "dataset_version": observation.get("dataset_version"),
            "evidence_format_version": evidence_format,
            "source_evidence_snapshot_sha256": observation.get("evidence_snapshot_sha256"),
        })
    return sorted(assignments, key=lambda row: str(row["question_id"]))


def select_diagnostic_questions(assignments: Sequence[Mapping[str, Any]], *, seed: str,
                                per_stratum: int = 6) -> list[str]:
    """Select by hash within type × initial annotated-support status only."""
    chosen: list[str] = []
    for question_type in ("bridge", "comparison"):
        for complete in (True, False):
            stratum = [row for row in assignments if row["question_type"] == question_type
                       and bool(row["initial_annotated_support_complete"]) is complete]
            if len(stratum) < per_stratum:
                raise ValueError(f"Insufficient cases in diagnostic stratum {question_type}/{complete}")
            ordered = sorted(stratum, key=lambda row: hashlib.sha256(
                f"{seed}|{row['question_id']}".encode()).hexdigest())
            chosen.extend(str(row["question_id"]) for row in ordered[:per_stratum])
    return chosen


def _answer_score(answer: object, reference: str) -> tuple[bool, float]:
    if not isinstance(answer, str) or not answer.strip():
        return False, 0.0
    return normalize_answer(answer) == normalize_answer(reference), token_f1(answer, reference)


def _contains_normalized_token_sequence(answer: object, reference: str) -> bool:
    """Return whether all normalized reference tokens occur contiguously in answer."""
    if not isinstance(answer, str):
        return False
    answer_tokens = normalize_answer(answer).split()
    reference_tokens = normalize_answer(reference).split()
    if not reference_tokens or len(reference_tokens) > len(answer_tokens):
        return False
    width = len(reference_tokens)
    return any(answer_tokens[index:index + width] == reference_tokens
        for index in range(len(answer_tokens) - width + 1))


def score_answer_assignments(assignments: Sequence[Mapping[str, Any]],
                             records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    assignment_by_id = {str(row["question_id"]): row for row in assignments}
    scored: list[dict[str, Any]] = []
    for record in records:
        qid = str(record["question_id"])
        assignment = assignment_by_id[qid]
        # Acquisition ledgers before the wrapper-contract revision stored the
        # AnswerGenerationResult fields at the top level. Preserve offline
        # rescoring compatibility while preferring the explicit nested form.
        result = record.get("result", record)
        reference = str(assignment["reference_answer_for_scoring_only"])
        candidate = result.get("answer")
        candidate_em, candidate_f1 = _answer_score(candidate, reference)
        candidate_reference_containment = _contains_normalized_token_sequence(candidate, reference)
        accepted = bool(result.get("operationally_accepted"))
        accepted_answer = candidate if accepted else None
        accepted_em, accepted_f1 = _answer_score(accepted_answer, reference)
        accepted_reference_containment = (accepted and candidate_reference_containment)
        evidence_by_id = {str(item["evidence_id"]): item for item in assignment[
            "initial_evidence" if record["condition"] == "five_passages" else "expanded_evidence"]}
        citations = [evidence_by_id[item] for item in result.get("citations", []) if item in evidence_by_id]
        cited_keys = {
            str(item.get("record_key", (item.get("reference") or {}).get("record_key")))
            for item in citations
            if item.get("record_key") is not None
            or (isinstance(item.get("reference"), Mapping)
                and item["reference"].get("record_key") is not None)
        }
        gold = set(str(item) for item in assignment["gold_support_ids_for_scoring_only"])
        scored.append({
            "scoring_version": UA005A_SCORING_VERSION,
            "assignment_id": str(record.get("assignment_id", f"{qid}:{record['condition']}")), "question_id": qid,
            "source_document_group": assignment["source_document_group"],
            "condition": str(record["condition"]), "question_type": assignment["question_type"],
            "initial_annotated_support_complete": assignment["initial_annotated_support_complete"],
            "newly_complete_support": assignment["newly_complete_support"],
            "positive_support_gain": int(assignment["support_gain"]) > 0,
            "supported_fraction": assignment["supported_fraction"],
            "coverage_available": assignment["coverage_available"],
            "candidate": candidate,
            "candidate_status": result.get("candidate_status"),
            "candidate_em": candidate_em if isinstance(candidate, str) and candidate.strip() else None,
            "candidate_token_f1": candidate_f1 if isinstance(candidate, str) and candidate.strip() else None,
            "candidate_reference_containment_lexical": candidate_reference_containment,
            "operationally_accepted": accepted,
            "operational_em": accepted_em,
            "operational_token_f1": accepted_f1,
            "operational_reference_containment_lexical": accepted_reference_containment,
            "citation_count": len(result.get("citations", [])),
            "citations_valid_visible": result.get("citations_valid_visible"),
            "annotated_citation_support_count": len(cited_keys.intersection(gold)),
            "annotated_citation_support_precision": (len(cited_keys.intersection(gold)) / len(cited_keys)
                if cited_keys else None),
            "annotated_citation_support_recall": (len(cited_keys.intersection(gold)) / len(gold)
                if gold else None),
            "execution_status": result.get("execution_status"),
            "validation_status": result.get("validation_status"),
            "token_usage": result.get("token_usage"), "latency_seconds": result.get("latency_seconds"),
            "request_elapsed_seconds": result.get("request_elapsed_seconds"),
        })
    return scored


def paired_answer_transitions(scored_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_question: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in scored_rows:
        by_question.setdefault(str(row["question_id"]), {})[str(row["condition"])] = row
    transitions = {"incorrect_to_correct": 0, "correct_to_incorrect": 0,
                   "correct_to_correct": 0, "incorrect_to_incorrect": 0}
    availability = {"became_available": 0, "became_unavailable": 0, "unchanged": 0}
    citation = {"became_valid": 0, "became_invalid": 0, "unchanged": 0}
    changed_text = 0
    records: list[dict[str, Any]] = []
    for qid, conditions in sorted(by_question.items()):
        if set(conditions) != set(ANSWER_CONDITIONS):
            raise ValueError(f"Paired answer conditions are incomplete for {qid}")
        left, right = conditions["five_passages"], conditions["eight_passages"]
        old, new = bool(left["operational_em"]), bool(right["operational_em"])
        key = ("correct_to_correct" if old and new else "correct_to_incorrect" if old else
               "incorrect_to_correct" if new else "incorrect_to_incorrect")
        transitions[key] += 1
        old_available, new_available = bool(left["operationally_accepted"]), bool(right["operationally_accepted"])
        availability["became_available" if not old_available and new_available else
                     "became_unavailable" if old_available and not new_available else "unchanged"] += 1
        old_valid, new_valid = left["citations_valid_visible"] is True, right["citations_valid_visible"] is True
        citation["became_valid" if not old_valid and new_valid else
                 "became_invalid" if old_valid and not new_valid else "unchanged"] += 1
        if left["candidate"] != right["candidate"]:
            changed_text += 1
        records.append({"question_id": qid, "five_em": int(old), "eight_em": int(new),
            "em_delta": int(new) - int(old),
            "f1_delta": float(right["operational_token_f1"]) - float(left["operational_token_f1"]),
            "five_available": old_available, "eight_available": new_available,
            "five_valid_citations": old_valid, "eight_valid_citations": new_valid,
            "answer_changed": left["candidate"] != right["candidate"],
            "source_document_group": left["source_document_group"]})
    return {"n_paired_questions": len(records), "exact_match_transitions": transitions,
        "operational_availability_transitions": availability, "citation_validity_transitions": citation,
        "answer_text_changed": changed_text, "question_records": records}


def _group_bootstrap_differences(records: Sequence[Mapping[str, Any]], *, resamples: int = 2000,
                                 seed: int = 55071) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(str(record["source_document_group"]), []).append(index)
    group_ids = sorted(groups)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {"exact_match": [], "token_f1": []}
    for _ in range(resamples):
        sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
        indices = [index for group_id in sampled for index in groups[str(group_id)]]
        draws["exact_match"].append(float(np.mean([records[i]["em_delta"] for i in indices])))
        draws["token_f1"].append(float(np.mean([records[i]["f1_delta"] for i in indices])))
    result: dict[str, Any] = {}
    for name, values in draws.items():
        result[name] = {"mean_difference": float(np.mean([record["em_delta"] if name == "exact_match"
            else record["f1_delta"] for record in records])),
            "ci95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))],
            "resamples": resamples, "seed": seed, "sampling_unit": "source-document group"}
    return result


def _policy_outcome(scores: Sequence[float], baseline: Sequence[Mapping[str, Any]],
                    expanded: Sequence[Mapping[str, Any]], k: int) -> dict[str, float]:
    probabilities = _selection_probabilities(scores, k)
    n = len(baseline)
    initial_em = sum(float(row["operational_em"]) for row in baseline) / n
    initial_f1 = sum(float(row["operational_token_f1"]) for row in baseline) / n
    delta_em = sum(probability * (float(new["operational_em"]) - float(old["operational_em"]))
                   for probability, old, new in zip(probabilities, baseline, expanded, strict=True))
    delta_f1 = sum(probability * (float(new["operational_token_f1"]) - float(old["operational_token_f1"]))
                   for probability, old, new in zip(probabilities, baseline, expanded, strict=True))
    improved = sum(probability * int(not bool(old["operational_em"]) and bool(new["operational_em"]))
                   for probability, old, new in zip(probabilities, baseline, expanded, strict=True))
    harmed = sum(probability * int(bool(old["operational_em"]) and not bool(new["operational_em"]))
                 for probability, old, new in zip(probabilities, baseline, expanded, strict=True))
    return {"selected": float(sum(probabilities)), "all_assignment_exact_match": initial_em + delta_em / n,
        "all_assignment_token_f1": initial_f1 + delta_f1 / n,
        "net_exact_match_change_cases": delta_em, "incorrect_to_correct": improved,
        "correct_to_incorrect": harmed, "answer_coverage": initial_em * 0.0 +
            (sum(float(row["operationally_accepted"]) for row in baseline) + sum(
                probability * (float(new["operationally_accepted"]) - float(old["operationally_accepted"]))
                for probability, old, new in zip(probabilities, baseline, expanded, strict=True))) / n}


def paired_policy_evaluation(assignments: Sequence[Mapping[str, Any]], scored_rows: Sequence[Mapping[str, Any]],
                             support_oof_path: Path, action_oof_path: Path, *,
                             random_repetitions: int = 1000, bootstrap_resamples: int = 2000,
                             seed: int = POLICY_SEED,
                             coverage_acquisition_overhead: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compose saved paired answers under fixed population allocation policies."""
    by_question: dict[str, dict[str, Mapping[str, Any]]] = {str(row["question_id"]): {}
        for row in assignments}
    for row in scored_rows:
        by_question[str(row["question_id"])][str(row["condition"])] = row
    ids = sorted(by_question)
    if any(set(by_question[qid]) != set(ANSWER_CONDITIONS) for qid in ids):
        raise ValueError("Policy evaluation requires both saved answer conditions for every question")
    initial = [by_question[qid]["five_passages"] for qid in ids]
    expanded = [by_question[qid]["eight_passages"] for qid in ids]
    assignment_by_id = {str(row["question_id"]): row for row in assignments}
    groups = [str(assignment_by_id[qid]["source_document_group"]) for qid in ids]
    supports = {(str(row["question_id"]), str(row["model"])): row
                for row in read_jsonl(support_oof_path)}
    action = {(str(row["question_id"]), int(row["budget"]), str(row["target"]), str(row["model"])): float(row["probability"])
              for row in read_jsonl(action_oof_path)}
    score_maps: dict[str, list[float]] = {
        "retrieval_only_uncertainty": [1 - float(supports[(qid, "retrieval_only")]["probability"]) for qid in ids],
        "structured_uncertainty": [1 - float(supports[(qid, "retrieval_only")]["probability"]
            if assignment_by_id[qid]["supported_fraction"] is None else
            supports[(qid, "simplified_supported_fraction_only")]["probability"]) for qid in ids],
        "unmet_requirement_rule": [1.0 if not assignment_by_id[qid]["fully_supported"] else 0.0 for qid in ids],
        "raw_supported_fraction": [1 - float(assignment_by_id[qid]["supported_fraction"])
            if assignment_by_id[qid]["supported_fraction"] is not None else 0.0 for qid in ids],
        "retrieval_only_expected_benefit": [action[(qid, 3, "newly_complete_support", "retrieval_only")] for qid in ids],
        "structured_expected_benefit": [action[(qid, 3, "newly_complete_support", "combined_compact")] for qid in ids],
    }
    score_maps["retrospective_answer_improvement_oracle"] = [
        float(new["operational_em"]) - float(old["operational_em"])
        for old, new in zip(initial, expanded, strict=True)]
    rng = np.random.default_rng(seed)
    curves: dict[str, Any] = {}
    resource_costs: dict[str, Any] = {}
    random_records: dict[str, Any] = {}
    for fraction in (0.10, 0.25, 0.50, 0.75, 1.00):
        k = math.floor(fraction * len(ids) + 1e-12)
        row_values: dict[str, Any] = {"initial_only": _policy_outcome([0.0] * len(ids), initial, expanded, 0),
            "retrieve_everyone": _policy_outcome([0.0] * len(ids), initial, expanded, len(ids))}
        for policy, scores in score_maps.items():
            row_values[policy] = _policy_outcome(scores, initial, expanded, k)
            probabilities = _selection_probabilities(scores, k)
            token_subtotal = 0.0
            token_unknown_weight = 0.0
            latency_subtotal = 0.0
            latency_unknown_weight = 0.0
            added_text_tokens = 0.0
            for index, (probability, before, after) in enumerate(zip(
                    probabilities, initial, expanded, strict=True)):
                chosen_weight = probability
                base_weight = 1.0 - probability
                for weight, result in ((base_weight, before), (chosen_weight, after)):
                    usage = result.get("token_usage") or {}
                    total = usage.get("total_tokens")
                    if total is None or not usage.get("usage_known"):
                        token_unknown_weight += weight
                    else:
                        token_subtotal += weight * float(total)
                    latency = result.get("latency_seconds")
                    if latency is None:
                        latency_unknown_weight += weight
                    else:
                        latency_subtotal += weight * float(latency)
                added = assignment_by_id[ids[index]]["expanded_evidence"][5:]
                added_text_tokens += probability * sum(
                    math.ceil(len(str(item["content"]).encode("utf-8")) / 4) for item in added)
            resource_costs.setdefault(str(fraction), {})[policy] = {
                "expected_answer_provider_calls": float(len(ids)),
                "known_answer_total_tokens": token_subtotal,
                "unknown_answer_usage_weight": token_unknown_weight,
                "known_answer_provider_latency_seconds": latency_subtotal,
                "unknown_answer_latency_weight": latency_unknown_weight,
                "additional_retrieval_actions": float(sum(probabilities)),
                "additional_unique_passages": float(3 * sum(probabilities)),
                "estimated_added_evidence_tokens_utf8_bytes_div_4": added_text_tokens,
                "scenario_b_full_coverage_acquisition_overhead": coverage_acquisition_overhead,
            }
        cost_policies: dict[str, list[float]] = {
            "initial_only": [0.0] * len(ids),
            "retrieve_everyone": [1.0] * len(ids),
            "random": [k / len(ids)] * len(ids) if ids else [],
        }
        for policy, probabilities in cost_policies.items():
            token_subtotal = 0.0
            token_unknown_weight = 0.0
            latency_subtotal = 0.0
            latency_unknown_weight = 0.0
            added_text_tokens = 0.0
            for index, (probability, before, after) in enumerate(zip(
                    probabilities, initial, expanded, strict=True)):
                for weight, result in ((1.0 - probability, before), (probability, after)):
                    usage = result.get("token_usage") or {}
                    total = usage.get("total_tokens")
                    if total is None or not usage.get("usage_known"):
                        token_unknown_weight += weight
                    else:
                        token_subtotal += weight * float(total)
                    latency = result.get("latency_seconds")
                    if latency is None:
                        latency_unknown_weight += weight
                    else:
                        latency_subtotal += weight * float(latency)
                added = assignment_by_id[ids[index]]["expanded_evidence"][5:]
                added_text_tokens += probability * sum(
                    math.ceil(len(str(item["content"]).encode("utf-8")) / 4) for item in added)
            resource_costs.setdefault(str(fraction), {})[policy] = {
                "expected_answer_provider_calls": float(len(ids)),
                "known_answer_total_tokens": token_subtotal,
                "unknown_answer_usage_weight": token_unknown_weight,
                "known_answer_provider_latency_seconds": latency_subtotal,
                "unknown_answer_latency_weight": latency_unknown_weight,
                "additional_retrieval_actions": float(sum(probabilities)),
                "additional_unique_passages": float(3 * sum(probabilities)),
                "estimated_added_evidence_tokens_utf8_bytes_div_4": added_text_tokens,
                "scenario_b_full_coverage_acquisition_overhead": coverage_acquisition_overhead,
            }
        random_draws: list[dict[str, float]] = []
        for _ in range(random_repetitions):
            selected: set[int] = set(int(index) for index in rng.choice(len(ids), size=k, replace=False)) if k else set()
            # Convert a realized random allocation to a probability vector for the shared scorer.
            row_values_for_draw = _policy_outcome([1.0 if i in selected else 0.0 for i in range(len(ids))],
                                                  initial, expanded, k)
            random_draws.append(row_values_for_draw)
        exact_random = _policy_outcome([0.0] * len(ids), initial, expanded, k)
        row_values["random"] = {key: float(np.mean([draw[key] for draw in random_draws]))
                                 for key in random_draws[0]} if random_draws else exact_random
        row_values["random"]["exact_expected_outcome"] = exact_random
        row_values["random"]["realized_random_sd"] = {key: float(np.std([draw[key] for draw in random_draws], ddof=1))
            for key in random_draws[0]} if len(random_draws) > 1 else {}
        curves[str(fraction)] = row_values
        random_records[str(fraction)] = {"repetitions": random_repetitions,
            "exact_expected_outcome": exact_random}
    transitions = paired_answer_transitions(scored_rows)
    # Paired group bootstrap reselects cases by score inside every resample.
    group_rows: dict[str, list[int]] = {}
    for index, group_id in enumerate(groups):
        group_rows.setdefault(group_id, []).append(index)
    group_ids = sorted(group_rows)
    bootstrap_rng = np.random.default_rng(seed + 1)
    primary_diffs: dict[str, list[float]] = {"structured_minus_random": [],
        "structured_minus_retrieval_only": []}
    for _ in range(bootstrap_resamples):
        sampled = bootstrap_rng.choice(group_ids, size=len(group_ids), replace=True)
        indices = [i for group_id in sampled for i in group_rows[str(group_id)]]
        sub_initial = [initial[i] for i in indices]
        sub_expanded = [expanded[i] for i in indices]
        sub_scores = {name: [values[i] for i in indices] for name, values in score_maps.items()}
        k = math.floor(.25 * len(indices))
        random_score = [0.0] * len(indices)
        random_outcome = _policy_outcome(random_score, sub_initial, sub_expanded, k)
        structured = _policy_outcome(sub_scores["structured_uncertainty"], sub_initial, sub_expanded, k)
        retrieval = _policy_outcome(sub_scores["retrieval_only_uncertainty"], sub_initial, sub_expanded, k)
        primary_diffs["structured_minus_random"].append(
            structured["all_assignment_exact_match"] - random_outcome["all_assignment_exact_match"])
        primary_diffs["structured_minus_retrieval_only"].append(
            structured["all_assignment_exact_match"] - retrieval["all_assignment_exact_match"])
    primary_comparisons = {}
    primary_point_values = curves["0.25"]
    for name, draws in primary_diffs.items():
        if name == "structured_minus_random":
            point = (primary_point_values["structured_uncertainty"]["all_assignment_exact_match"] -
                     primary_point_values["random"]["exact_expected_outcome"]["all_assignment_exact_match"])
        else:
            point = (primary_point_values["structured_uncertainty"]["all_assignment_exact_match"] -
                     primary_point_values["retrieval_only_uncertainty"]["all_assignment_exact_match"])
        primary_comparisons[name] = {"point_difference_all_assignment_exact_match": float(point),
            "bootstrap_mean_difference": float(np.mean(draws)),
            "ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
            "resamples": bootstrap_resamples, "seed": seed + 1,
            "sampling_unit": "source-document group; allocations reconstructed within each resample"}
    support_fold_rows = {str(row["question_id"]): row for row in read_jsonl(support_oof_path)
        if row.get("model") == "retrieval_only"}
    fold_by_id = {qid: int(row["fold"]) for qid, row in support_fold_rows.items()}
    fold_indexes: dict[int, list[int]] = {}
    for index, qid in enumerate(ids):
        fold_indexes.setdefault(fold_by_id[qid], []).append(index)
    exact_total = math.floor(.25 * len(ids))
    fold_quotas = {fold: math.floor(.25 * len(indexes)) for fold, indexes in fold_indexes.items()}
    remainder = exact_total - sum(fold_quotas.values())
    extra_folds = sorted(fold_indexes, key=lambda fold: (-(.25 * len(fold_indexes[fold]) -
        fold_quotas[fold]), fold))[:remainder]
    for fold in extra_folds:
        fold_quotas[fold] += 1
    fold_local: dict[str, Any] = {"allocation_count": exact_total, "quotas_by_fold": {
        str(fold): fold_quotas[fold] for fold in sorted(fold_quotas)},
        "scores_ranked_within_fold": True, "outcomes": {}}
    fold_policy_scores = {**score_maps, "random_exact": [0.0] * len(ids)}
    for policy, score_values in fold_policy_scores.items():
        probabilities = [0.0] * len(ids)
        for fold, indexes in fold_indexes.items():
            local = _selection_probabilities([score_values[index] for index in indexes], fold_quotas[fold])
            for index, probability in zip(indexes, local, strict=True):
                probabilities[index] = probability
        delta_em = sum(p * (float(new["operational_em"]) - float(old["operational_em"]))
            for p, old, new in zip(probabilities, initial, expanded, strict=True))
        delta_f1 = sum(p * (float(new["operational_token_f1"]) - float(old["operational_token_f1"]))
            for p, old, new in zip(probabilities, initial, expanded, strict=True))
        fold_local["outcomes"][policy] = {"tie_averaged_additional_exact_matches": float(delta_em),
            "all_assignment_exact_match": float(np.mean([float(row["operational_em"]) for row in initial]) +
                delta_em / len(ids)), "all_assignment_token_f1": float(
                np.mean([float(row["operational_token_f1"]) for row in initial]) + delta_f1 / len(ids)),
            "selected": float(sum(probabilities))}
    return {"schema_version": "ua005a-policy-results-v1", "population": len(ids),
        "primary_fraction": .25, "primary_allocations": math.floor(.25 * len(ids)),
        "allocation_curves": curves, "random_allocations": random_records,
        "resource_costs": resource_costs,
        "primary_group_bootstrap_comparisons": primary_comparisons,
        "fold_local_sensitivity": fold_local,
        "paired_transitions": {key: value for key, value in transitions.items() if key != "question_records"},
        "gold_outcomes_used_for_policy_selection": ["retrospective_answer_improvement_oracle only"],
        "policy_predictions": "fixed UA-004B/C development OOF predictions; no refitting"}
