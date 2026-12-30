"""Offline action-benefit prediction and population-level retrieval allocation.

All outcomes in this module concern annotated reference support. They do not
measure semantic sufficiency or answer improvement. Gold annotations enter
only outcome construction, never predictor features or retrieval queries.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .contracts import EvidenceReference
from .retrieval_bm25 import BM25Retriever
from .support_modeling import _union_groups

SCHEMA_VERSION = "ua004b-action-outcomes-v1"
ACTION_FEATURE_SCHEMA = "ua004b-action-benefit-features-v1"
ALLOCATION_SCHEMA = "ua004c-population-allocation-v1"
ACTION_BUDGETS = (1, 3, 5)
POPULATION_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
RETRIEVAL_FEATURES = ("bm25_top_score", "bm25_top_two_margin", "question_term_coverage")
MODEL_CONFIGS: dict[str, tuple[str, ...]] = {
    "retrieval_only": RETRIEVAL_FEATURES,
    "supported_fraction_only": ("supported_fraction",),
    "fully_supported_rule": ("all_requirements_fully_supported",),
    "combined_compact": ("supported_fraction", "bm25_top_score", "bm25_top_two_margin"),
}


@dataclass(frozen=True)
class ActionBudget:
    """Per-selected-investigation retrieval allowance."""

    additional_unique_passages: int
    maximum_search_attempts: int = 1

    def __post_init__(self) -> None:
        if self.additional_unique_passages < 1 or self.maximum_search_attempts < 1:
            raise ValueError("an executed action needs positive passage and search limits")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_hash(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected JSON object")
        rows.append(value)
    return rows


def _approx_tokens(text: str) -> int:
    """UTF-8-byte/4 estimate; not tokenizer output."""
    return max(1, math.ceil(len(text.encode("utf-8")) / 4))


def build_action_outcomes(
    observations_path: Path,
    structured_features_path: Path,
    source_parquet_path: Path,
    corpus_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build development-only fixed-BM25 action outcomes for budgets 1/3/5."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - optional local data reader
        raise RuntimeError("UA-004B outcome construction requires the baseline pyarrow dependency") from exc

    payload = json.loads(observations_path.read_text(encoding="utf-8"))
    observations = [row for row in payload["observations"] if row.get("partition") == "development"]
    features_by_id = {str(row["question_id"]): row for row in _load_jsonl(structured_features_path)
                      if row.get("partition") == "development"}
    source_rows = {str(row["id"]): row for row in parquet.read_table(source_parquet_path).to_pylist()}
    if len(observations) != 138 or len(features_by_id) != 138:
        raise ValueError("expected the complete 138-question development acquisition")
    if len({str(row["question_id"]) for row in observations}) != 138:
        raise ValueError("development observations contain duplicate question identities")

    feature_rows: list[dict[str, Any]] = []
    outcome_rows: list[dict[str, Any]] = []
    parity: list[str] = []
    for observation in observations:
        qid = str(observation["question_id"])
        source_id = str(observation["source_question_id"])
        source = source_rows[source_id]
        corpus_path = corpus_dir / f"{hashlib.sha256(qid.encode()).hexdigest()[:20]}.json"
        if not corpus_path.is_file():
            raise FileNotFoundError(f"saved corpus snapshot unavailable for {qid}: {corpus_path}")
        documents = json.loads(corpus_path.read_text(encoding="utf-8"))
        if not isinstance(documents, list):
            raise ValueError(f"saved corpus for {qid} is not a document list")
        corpus_hash = str(observation["execution_configuration"]["corpus_sha256"])
        version = f"sha256:{corpus_hash}"
        references = [EvidenceReference(source="configured_corpus", record_key=str(doc["id"]),
                         field="document", dataset_version=version, snapshot=0) for doc in documents]
        retriever = BM25Retriever(references, documents, dataset_version=version, snapshot=0)
        retrieval_started = time.perf_counter()
        ranked = retriever.retrieve(str(source["question"]), top_k=len(documents))
        ranking_latency = time.perf_counter() - retrieval_started
        initial = observation["primary_result"]["evidence"]
        initial_ids = [str(item["reference"]["record_key"]) for item in initial]
        ranked_initial = [result.reference.record_key for result in ranked[:5]]
        if initial_ids != ranked_initial:
            raise ValueError(f"BM25 replay changed the saved initial ranking for {qid}")
        saved_scores = [float(item["retrieval_score"]) for item in initial]
        replay_scores = [float(result.score) for result in ranked[:5]]
        if not np.allclose(saved_scores, replay_scores, rtol=1e-10, atol=1e-10):
            raise ValueError(f"BM25 replay scores differ from the saved evidence for {qid}")
        parity.append(qid)

        facts = source["supporting_facts"]
        gold_support = {f"{title}::sentence:{int(index)}" for title, index in
                        zip(facts["title"], facts["sent_id"], strict=True)}
        if not gold_support:
            raise ValueError(f"positive support annotation is unexpectedly empty for {qid}")
        initial_support = gold_support.intersection(initial_ids)
        if not math.isclose(len(initial_support) / len(gold_support),
                            float(observation["evidence_support"]["visible_positive_support_recall"]),
                            abs_tol=1e-12):
            raise ValueError(f"reconstructed initial support recall differs for {qid}")

        group_a = observation["inference_features"]["A_retrieval_only"]
        structured = features_by_id[qid]["feature"]
        has_coverage = bool(structured.get("coverage_available"))
        values = {name: float(group_a[name]) if group_a.get(name) is not None else None
                  for name in RETRIEVAL_FEATURES}
        values["supported_fraction"] = (float(structured["supported_fraction"])
                                        if has_coverage and structured.get("supported_fraction") is not None else None)
        values["all_requirements_fully_supported"] = (
            float(structured["supported_fraction"] == 1.0 and structured.get("unsupported_fraction") == 0.0
                  and structured.get("partially_supported_fraction") == 0.0
                  and structured.get("unclear_fraction") == 0.0)
            if has_coverage and structured.get("supported_fraction") is not None else None)
        supported_value = values["supported_fraction"]
        support_band = ("missing" if supported_value is None else "zero" if supported_value == 0.0 else
                        "partial_fraction" if supported_value < 1.0 else "one")
        unmet_requirement = (has_coverage and
            (float(structured.get("unsupported_fraction", 0.0) or 0.0) > 0.0 or
             float(structured.get("partially_supported_fraction", 0.0) or 0.0) > 0.0))
        feature_rows.append({"question_id": qid, "feature_schema": ACTION_FEATURE_SCHEMA,
                             "features": values, "coverage_available": has_coverage,
                             "decomposition_available": bool(structured.get("decomposition_available")),
                             "case_type": f"{source['type']}/{source['level']}",
                             "eligible_under_ua004a_rule": bool(unmet_requirement)})

        rank_ids = [str(result.reference.record_key) for result in ranked]
        rank_by_id = {str(result.reference.record_key): result for result in ranked}
        for additional_budget in ACTION_BUDGETS:
            action_budget = ActionBudget(additional_unique_passages=additional_budget)
            requested_prefix = min(len(ranked), 5 + action_budget.additional_unique_passages)
            prefix = rank_ids[:requested_prefix]
            added_ids = [identifier for identifier in prefix if identifier not in set(initial_ids)]
            added_ids = added_ids[:action_budget.additional_unique_passages]
            final_ids = set(initial_ids) | set(added_ids)
            acquired_support = gold_support.intersection(final_ids)
            recovered = gold_support.intersection(added_ids)
            evidence_texts = [str(rank_by_id[identifier].record.get("text", "")) for identifier in added_ids]
            initial_recall = len(initial_support) / len(gold_support)
            final_recall = len(acquired_support) / len(gold_support)
            outcome_rows.append({
                "question_id": qid, "source_question_id": source_id,
                "case_type": f"{source['type']}/{source['level']}",
                "coverage_available": has_coverage,
                "supported_fraction": values["supported_fraction"],
                "supported_fraction_band": support_band,
                "eligible_under_ua004a_rule": bool(unmet_requirement),
                "additional_passage_budget": additional_budget,
                "retrieval_attempts": action_budget.maximum_search_attempts,
                "maximum_search_attempts": action_budget.maximum_search_attempts,
                "retrieval_candidates_returned": requested_prefix,
                "corpus_passages_scored": len(documents),
                "unfilled_passage_budget": additional_budget - len(added_ids),
                "ranking_exhausted_or_shortfall": len(added_ids) < additional_budget,
                "duplicate_initial_passages_reinspected": len(set(prefix).intersection(initial_ids)),
                "realized_unique_additional_passages": len(added_ids),
                "additional_passage_ids": added_ids,
                "additional_passage_scores": [float(rank_by_id[item].score) for item in added_ids],
                "additional_evidence_tokens_estimate": sum(_approx_tokens(text) for text in evidence_texts),
                "initial_support_recall": initial_recall, "final_acquired_support_recall": final_recall,
                "absolute_support_gain": final_recall - initial_recall,
                "additional_annotated_support_passages_recovered": len(recovered),
                "positive_support_gain": bool(recovered),
                "newly_complete_support": bool(not gold_support.issubset(initial_ids) and gold_support <= final_ids),
                "complete_support_initial": bool(gold_support <= set(initial_ids)),
                "complete_support_final": bool(gold_support <= final_ids),
                "retrieval_latency_seconds": ranking_latency,
            })

    groups = _union_groups(observations, corpus_dir)
    for feature_row in feature_rows:
        feature_row["source_document_group"] = groups[feature_row["question_id"]]
    for outcome in outcome_rows:
        outcome["source_document_group"] = groups[outcome["question_id"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "predictor_features.jsonl", feature_rows)
    _write_jsonl(output_dir / "action_outcomes.jsonl", outcome_rows)
    manifest = {
        "schema_version": SCHEMA_VERSION, "feature_schema": ACTION_FEATURE_SCHEMA,
        "dataset_population": "UA-003A HotpotQA distractor development partition",
        "n_questions": 138, "budgets": list(ACTION_BUDGETS),
        "retrieval": "existing BM25Retriever on each question's supplied distractor corpus; original question query",
        "retrieval_parameters": {"k1": 1.5, "b": 0.75,
            "ranking_tie_break": "descending BM25 score then stable evidence identifier",
            "one_search_attempt_per_action": True},
        "initial_evidence": "saved UA-003A five-passage snapshot; exact ID and BM25 score parity checked",
        "primary_target": "newly_complete_support", "secondary_targets": ["positive_support_gain", "absolute_support_gain"],
        "gold_labels_used_only_for": ["support outcome construction"],
        "predictor_exclusions": ["gold support identities/counts", "answers", "question IDs", "source titles", "future outcomes"],
        "estimated_evidence_token_method": "ceil(UTF-8 byte length / 4), minimum 1 per passage; approximate, not tokenizer measurement",
        "source_document_groups": len(set(groups.values())), "ranking_parity_questions": parity,
        "three_passage_outcome_counts": {
            "all_development": _outcome_counts([row for row in outcome_rows if row["additional_passage_budget"] == 3]),
            "eligible_under_previous_pilot_rule": _outcome_counts([row for row in outcome_rows
                if row["additional_passage_budget"] == 3 and row["eligible_under_ua004a_rule"]]),
            "ineligible_under_previous_pilot_rule": _outcome_counts([row for row in outcome_rows
                if row["additional_passage_budget"] == 3 and not row["eligible_under_ua004a_rule"]]),
        },
        "input_sha256": {str(path): _sha256(path) for path in
                         (observations_path, structured_features_path, source_parquet_path)},
        "action_outcome_rows": len(outcome_rows),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _outcome_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"n": len(rows), "positive_support_gain": sum(bool(row["positive_support_gain"]) for row in rows),
        "newly_complete_support": sum(bool(row["newly_complete_support"]) for row in rows),
        "fully_supported_initial_annotation": sum(bool(row["complete_support_initial"]) for row in rows),
        "by_question_type": {case_type: {
            "n": sum(row["case_type"] == case_type for row in rows),
            "positive_support_gain": sum(row["case_type"] == case_type and bool(row["positive_support_gain"]) for row in rows),
            "newly_complete_support": sum(row["case_type"] == case_type and bool(row["newly_complete_support"]) for row in rows)}
            for case_type in sorted({str(row["case_type"]) for row in rows})},
        "by_coverage_availability": {str(available): {
            "n": sum(bool(row["coverage_available"]) is available for row in rows),
            "positive_support_gain": sum(bool(row["coverage_available"]) is available and bool(row["positive_support_gain"]) for row in rows),
            "newly_complete_support": sum(bool(row["coverage_available"]) is available and bool(row["newly_complete_support"]) for row in rows)}
            for available in (True, False)},
        "by_supported_fraction_band": {band: {
            "n": sum(row["supported_fraction_band"] == band for row in rows),
            "positive_support_gain": sum(row["supported_fraction_band"] == band and bool(row["positive_support_gain"]) for row in rows),
            "newly_complete_support": sum(row["supported_fraction_band"] == band and bool(row["newly_complete_support"]) for row in rows)}
            for band in sorted({str(row["supported_fraction_band"]) for row in rows})}}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float | None]:
    clipped = np.clip(probability, 1e-7, 1 - 1e-7)
    has_both_classes = len(np.unique(y)) == 2
    return {"auroc": float(roc_auc_score(y, probability)) if has_both_classes else None,
            "average_precision": float(average_precision_score(y, probability)) if has_both_classes else None,
            "brier_score": float(brier_score_loss(y, probability)),
            "log_loss": float(log_loss(y, clipped, labels=[0, 1]))}


def _all_metric_difference_cis(y: np.ndarray, left: np.ndarray, right: np.ndarray, groups: np.ndarray,
                               *, seed: int, resamples: int) -> dict[str, Any]:
    """Paired group bootstrap for all reported scores with one shared resample stream."""
    metric_names = ("auroc", "average_precision", "brier_score", "log_loss")
    group_rows: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_rows.setdefault(str(group), []).append(index)
    identifiers = list(group_rows)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {metric: [] for metric in metric_names}
    for _ in range(resamples):
        sampled = rng.choice(identifiers, size=len(identifiers), replace=True)
        indexes = np.concatenate([np.asarray(group_rows[str(group)], dtype=int) for group in sampled])
        left_values = _metrics(y[indexes], left[indexes])
        right_values = _metrics(y[indexes], right[indexes])
        for metric in metric_names:
            left_value, right_value = left_values[metric], right_values[metric]
            if left_value is not None and right_value is not None:
                draws[metric].append(left_value - right_value)
    left_full, right_full = _metrics(y, left), _metrics(y, right)
    result: dict[str, Any] = {}
    for metric in metric_names:
        left_value, right_value = left_full[metric], right_full[metric]
        values = draws[metric]
        result[metric] = {"difference": (left_value - right_value
                                             if left_value is not None and right_value is not None else None),
            "ci95": ([float(np.quantile(values, .025)), float(np.quantile(values, .975))] if values else None),
            "valid_resamples": len(values), "resamples": resamples, "seed": seed}
    return result


def fit_action_benefit_models(feature_path: Path, outcome_path: Path, support_oof_path: Path,
                              output_dir: Path, *, bootstrap_resamples: int = 1000,
                              bootstrap_seed: int = 44031) -> dict[str, Any]:
    """Fit fixed, grouped-OOF logistic benefit models on development cases only."""
    feature_rows = {str(row["question_id"]): row for row in _load_jsonl(feature_path)}
    all_outcomes = _load_jsonl(outcome_path)
    oof = [row for row in _load_jsonl(support_oof_path) if row.get("model") == "retrieval_only"]
    if len(oof) != 138 or len(feature_rows) != 138:
        raise ValueError("expected 138 development rows and common-fold retrieval predictions")
    fold_by_id = {str(row["question_id"]): int(row["fold"]) for row in oof}
    if len(fold_by_id) != 138:
        raise ValueError("duplicate or missing grouped fold assignment")
    group_by_id = {qid: str(feature_rows[qid]["source_document_group"]) for qid in feature_rows}
    if any(len({fold_by_id[qid] for qid, group in group_by_id.items() if group == value}) > 1
           for value in set(group_by_id.values())):
        raise ValueError("saved support-model folds split a source-document group")
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_all: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for budget in ACTION_BUDGETS:
        outcomes = {str(row["question_id"]): row for row in all_outcomes
                    if int(row["additional_passage_budget"]) == budget}
        if len(outcomes) != 138:
            raise ValueError(f"budget {budget} does not have 138 outcomes")
        ids = sorted(feature_rows, key=lambda qid: qid)
        y_targets = {
            "newly_complete_support": np.asarray([int(outcomes[qid]["newly_complete_support"]) for qid in ids]),
            "positive_support_gain": np.asarray([int(outcomes[qid]["positive_support_gain"]) for qid in ids]),
        }
        groups = np.asarray([group_by_id[qid] for qid in ids])
        folds = np.asarray([fold_by_id[qid] for qid in ids])
        features = [feature_rows[qid]["features"] for qid in ids]
        for target_name, y in y_targets.items():
            if min(int(y.sum()), int(len(y) - y.sum())) < 2:
                raise ValueError(f"budget {budget}/{target_name} cannot support grouped CV")
            models: dict[str, np.ndarray] = {name: np.full(len(ids), np.nan) for name in
                                             ("constant", *MODEL_CONFIGS)}
            for fold in sorted(set(folds)):
                train = folds != fold
                test = folds == fold
                if len(np.unique(y[train])) < 2:
                    raise ValueError(f"single-class training fold {fold} for {target_name}")
                prevalence = float(y[train].mean())
                models["constant"][test] = prevalence
                for model_name, names in MODEL_CONFIGS.items():
                    matrix = np.asarray([[features[index].get(name)
                                          for name in names] for index in range(len(ids))], dtype=float)
                    estimator = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              LogisticRegression(C=1.0, max_iter=2000, random_state=37))
                    estimator.fit(matrix[train], y[train])
                    models[model_name][test] = estimator.predict_proba(matrix[test])[:, 1]
            model_summary: dict[str, Any] = {}
            for model_name, prediction in models.items():
                metric_values = _metrics(y, prediction)
                fold_metric_rows = [{"fold": int(fold), "n": int((folds == fold).sum()),
                    "positives": int(y[folds == fold].sum()),
                    **_metrics(y[folds == fold], prediction[folds == fold])}
                    for fold in sorted(set(folds))]
                fold_aurocs = [float(row["auroc"]) for row in fold_metric_rows if row["auroc"] is not None]
                fold_average_precisions = [float(row["average_precision"]) for row in fold_metric_rows
                                           if row["average_precision"] is not None]
                model_summary[model_name] = {"n": len(y), "positives": int(y.sum()),
                    "prevalence": float(y.mean()), **metric_values,
                    "within_fold_mean_auroc": float(np.mean(fold_aurocs)) if fold_aurocs else None,
                    "within_fold_mean_average_precision": (float(np.mean(fold_average_precisions))
                                                            if fold_average_precisions else None),
                    **({"theoretical_constant_score_discrimination": {"auroc": 0.5,
                        "average_precision": float(y.mean()),
                        "interpretation": "one constant score; distinct from pooled fold-specific prevalence scores"}}
                       if model_name == "constant" else {}),
                    "fold_metrics": fold_metric_rows}
                for index, qid in enumerate(ids):
                    predictions_all.append({"question_id": qid, "fold": int(folds[index]),
                        "budget": budget, "target": target_name, "model": model_name,
                        "probability": float(prediction[index]), "observed": int(y[index]),
                        "source_document_group": groups[index]})
            comparisons = {}
            for left_name, right_name in (("supported_fraction_only", "retrieval_only"),
                                          ("combined_compact", "retrieval_only"),
                                          ("combined_compact", "supported_fraction_only")):
                comparisons[f"{left_name}_minus_{right_name}"] = _all_metric_difference_cis(
                    y, models[left_name], models[right_name], groups,
                    seed=bootstrap_seed + budget, resamples=bootstrap_resamples)
            model_summary["paired_metric_differences"] = comparisons
            summaries[f"{budget}:{target_name}"] = model_summary
    _write_jsonl(output_dir / "action_oof_predictions.jsonl", predictions_all)
    summary = {"schema_version": "ua004b-action-models-v1", "training_population": "development only",
        "n": 138, "group_count": len(set(group_by_id.values())), "source_document_grouped_folds": True,
        "folds_reused_from": str(support_oof_path), "models": summaries,
        "model_configurations": {name: list(names) for name, names in MODEL_CONFIGS.items()},
        "preprocessing": "per-fold median imputation, standard scaling and regularized logistic regression C=1",
        "missing_structured_coverage": "median imputed from each training fold; no explicit missing indicator in benefit models",
        "continuous_support_gain": "descriptive only; no regression fitted",
        "bootstrap": {"resamples": bootstrap_resamples, "seed": bootstrap_seed,
                      "unit": "source-document group, conditional on cross-fitted predictions"}}
    (output_dir / "action_model_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _rank_key(score: float, qid: str, policy: str, seed: int) -> tuple[float, str]:
    return (-float(score), hashlib.sha256(f"{policy}|{seed}|{qid}".encode()).hexdigest())


def _selected_indices(ids: Sequence[str], scores: Sequence[float], k: int,
                      policy: str, seed: int) -> list[int]:
    return sorted(range(len(ids)), key=lambda i: _rank_key(scores[i], ids[i], policy, seed))[:k]


def _selection_probabilities(scores: Sequence[float], k: int) -> list[float]:
    """Equal-probability inclusion for a score tie at an allocation boundary."""
    if k < 0 or k > len(scores):
        raise ValueError("allocation count must be between zero and population size")
    if k == 0:
        return [0.0] * len(scores)
    if k == len(scores):
        return [1.0] * len(scores)
    boundary = sorted((float(value) for value in scores), reverse=True)[k - 1]
    above = [float(value) > boundary for value in scores]
    tied = [float(value) == boundary for value in scores]
    tied_probability = (k - sum(above)) / sum(tied)
    return [1.0 if is_above else tied_probability if is_tied else 0.0
            for is_above, is_tied in zip(above, tied, strict=True)]


def _tie_averaged_policy_outcome(scores: Sequence[float], rows: Sequence[Mapping[str, Any]],
                                 k: int, all_n: int | None = None) -> dict[str, float | int]:
    """Expected additive outcomes under uniform choice among boundary ties.

    Ratios are ratios of expected numerators and denominators. At the primary
    budget each selected case contributes exactly three unique passages, so
    the passage denominator is fixed and this is also the exact expected rate.
    """
    if len(scores) != len(rows):
        raise ValueError("scores and outcome rows must align")
    probabilities = _selection_probabilities(scores, k)
    return _weighted_policy_outcome(probabilities, rows, all_n)


def _weighted_policy_outcome(probabilities: Sequence[float], rows: Sequence[Mapping[str, Any]],
                             all_n: int | None = None) -> dict[str, float | int]:
    """Evaluate expected additive outcomes for specified case-inclusion weights."""
    if len(probabilities) != len(rows):
        raise ValueError("selection probabilities and outcome rows must align")
    population_n = all_n if all_n is not None else len(rows)
    initial_recall_sum = sum(float(row["initial_support_recall"]) for row in rows)
    initial_complete = sum(int(bool(row["complete_support_initial"])) for row in rows)
    selected = sum(probabilities)
    newly_complete = sum(probability * int(bool(row["newly_complete_support"]))
                         for probability, row in zip(probabilities, rows, strict=True))
    added = sum(probability * int(row["realized_unique_additional_passages"])
                for probability, row in zip(probabilities, rows, strict=True))
    recovered = sum(probability * int(row["additional_annotated_support_passages_recovered"])
                    for probability, row in zip(probabilities, rows, strict=True))
    positive = sum(probability * int(bool(row["positive_support_gain"]))
                   for probability, row in zip(probabilities, rows, strict=True))
    return {"selected_investigations": float(selected), "newly_complete_cases": float(newly_complete),
        "final_complete_support_rate": (initial_complete + newly_complete) / population_n,
        "additional_annotated_support_passages_recovered": float(recovered),
        "mean_acquired_support_recall": (initial_recall_sum + sum(
            probability * float(row["absolute_support_gain"])
            for probability, row in zip(probabilities, rows, strict=True))) / population_n,
        "positive_gain_actions": float(positive), "zero_gain_actions": float(selected - positive),
        "realized_unique_additional_passages": float(added),
        "newly_complete_cases_per_100_unique_passages": 100.0 * newly_complete / added if added else 0.0,
        "additional_evidence_tokens_estimate": sum(probability * int(row["additional_evidence_tokens_estimate"])
            for probability, row in zip(probabilities, rows, strict=True)),
        "retrieval_attempts": sum(probability * int(row["retrieval_attempts"])
            for probability, row in zip(probabilities, rows, strict=True))}


def _population_budget(fraction: float, n: int) -> int:
    return min(n, math.floor(fraction * n + 1e-12))


def _policy_outcome(selected: Sequence[int], rows: Sequence[Mapping[str, Any]], all_n: int,
                    initial_complete_count: int) -> dict[str, float | int]:
    chosen = [rows[index] for index in selected]
    added = sum(int(row["realized_unique_additional_passages"]) for row in chosen)
    new_complete = sum(int(bool(row["newly_complete_support"])) for row in chosen)
    gain_support = sum(int(row["additional_annotated_support_passages_recovered"]) for row in chosen)
    gain_cases = sum(int(bool(row["positive_support_gain"])) for row in chosen)
    retrieval_latency = sum(float(row.get("retrieval_latency_seconds") or 0.0) for row in chosen)
    final_recall_sum = sum(float(row["initial_support_recall"]) for row in rows)
    final_recall_sum += sum(float(row["absolute_support_gain"]) for row in chosen)
    final_recall_mean = final_recall_sum / all_n
    return {"selected_investigations": len(chosen), "newly_complete_cases": new_complete,
        "final_complete_support_rate": (initial_complete_count + new_complete) / all_n,
        "additional_annotated_support_passages_recovered": gain_support,
        "mean_acquired_support_recall": final_recall_mean,
        "positive_gain_actions": gain_cases, "zero_gain_actions": len(chosen) - gain_cases,
        "realized_unique_additional_passages": added,
        "newly_complete_cases_per_100_unique_passages": 100.0 * new_complete / added if added else 0.0,
        "additional_evidence_tokens_estimate": sum(int(row["additional_evidence_tokens_estimate"]) for row in chosen),
        "retrieval_attempts": sum(int(row["retrieval_attempts"]) for row in chosen),
        "retrieval_latency_seconds": retrieval_latency,
        "mean_retrieval_latency_seconds": retrieval_latency / len(chosen) if chosen else 0.0}


def evaluate_allocations(feature_path: Path, outcome_path: Path, existing_oof_path: Path,
                         action_oof_path: Path, output_path: Path, *, random_repetitions: int = 1000,
                         tie_seeds: int = 20, bootstrap_resamples: int = 1000,
                         seed: int = 44041) -> dict[str, Any]:
    """Evaluate fixed population allocation rules against saved offline outcomes."""
    features = {str(row["question_id"]): row for row in _load_jsonl(feature_path)}
    all_outcomes = _load_jsonl(outcome_path)
    oof_rows = _load_jsonl(existing_oof_path)
    action_rows = _load_jsonl(action_oof_path)
    ids = sorted(features)
    existing = {(str(row["question_id"]), str(row["model"])): float(row["probability"]) for row in oof_rows}
    action = {(str(row["question_id"]), int(row["budget"]), str(row["target"]), str(row["model"])):
              float(row["probability"]) for row in action_rows}
    group = {qid: str(features[qid]["source_document_group"]) for qid in ids}
    coverage = {qid: features[qid]["features"].get("supported_fraction") for qid in ids}
    fully = {qid: features[qid]["features"].get("all_requirements_fully_supported") for qid in ids}
    initial_retrieval = {qid: existing[(qid, "retrieval_only")] for qid in ids}
    structured_base = {qid: (existing[(qid, "retrieval_only")] if coverage[qid] is None else
                             existing[(qid, "simplified_supported_fraction_only")]) for qid in ids}
    primary_budget = 3
    outcomes_by_budget = {budget: {str(row["question_id"]): row for row in all_outcomes
                                   if int(row["additional_passage_budget"]) == budget}
                          for budget in ACTION_BUDGETS}
    if any(len(rows) != len(ids) for rows in outcomes_by_budget.values()):
        raise ValueError("allocation dataset does not cover every action budget and development question")
    initial_complete = sum(int(bool(outcomes_by_budget[primary_budget][qid]["complete_support_initial"])) for qid in ids)
    action_scores = {
        "retrieval_only_expected_benefit": {qid: action[(qid, primary_budget, "newly_complete_support", "retrieval_only")] for qid in ids},
        "structured_expected_benefit": {qid: action[(qid, primary_budget, "newly_complete_support", "combined_compact")] for qid in ids},
    }
    score_maps: dict[str, dict[str, float]] = {
        "retrieval_only_uncertainty": {qid: 1.0 - initial_retrieval[qid] for qid in ids},
        "structured_uncertainty": {qid: 1.0 - structured_base[qid] for qid in ids},
        # Missing coverage receives no priority in this raw-score diagnostic;
        # it is not interpreted as zero support or as a learned prediction.
        "raw_supported_fraction": {qid: (1.0 - float(coverage[qid]) if coverage[qid] is not None else 0.0)
                                    for qid in ids},
        "unmet_requirement_rule": {qid: 1.0 - (float(fully[qid]) if fully[qid] is not None else 0.0) for qid in ids},
        **action_scores,
    }
    score_maps["retrospective_oracle"] = {qid: float(outcomes_by_budget[primary_budget][qid]["newly_complete_support"]) for qid in ids}

    random_rng = np.random.default_rng(seed)
    random_results: dict[str, Any] = {}
    policy_results: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    tie_sensitivity: dict[str, Any] = {}
    for budget in ACTION_BUDGETS:
        cases = [outcomes_by_budget[budget][qid] for qid in ids]
        curve_rows: dict[str, Any] = {}
        per_policy: dict[str, Any] = {}
        for fraction in POPULATION_FRACTIONS:
            k = _population_budget(fraction, len(ids))
            result_by_policy: dict[str, Any] = {}
            for policy, values in score_maps.items():
                scores = [values[qid] for qid in ids]
                chosen = _selected_indices(ids, scores, k, policy, seed)
                result_by_policy[policy] = {"fraction": fraction, "population_action_budget": k,
                    **_policy_outcome(chosen, cases, len(ids), initial_complete)}
                result_by_policy[policy]["tie_averaged_expected_outcome"] = _tie_averaged_policy_outcome(
                    scores, cases, k)
            result_by_policy["no_additional"] = {"fraction": fraction, "population_action_budget": 0,
                **_policy_outcome([], cases, len(ids), initial_complete)}
            result_by_policy["retrieve_everyone_reference"] = {"fraction": fraction,
                "population_action_budget": len(ids),
                **_policy_outcome(list(range(len(ids))), cases, len(ids), initial_complete),
                "budget_matched": False}
            draws: list[dict[str, float]] = []
            for _ in range(random_repetitions):
                chosen = random_rng.choice(len(ids), size=k, replace=False).tolist()
                draws.append(_policy_outcome(chosen, cases, len(ids), initial_complete))
            random_results[f"budget={budget}:fraction={fraction:.2f}"] = {
                "repetitions": random_repetitions,
                "metrics_mean": {key: float(np.mean([draw[key] for draw in draws])) for key in draws[0]},
                "metrics_sd": {key: float(np.std([draw[key] for draw in draws], ddof=1)) for key in draws[0]},
                "newly_complete_cases_q05_q95": [float(np.quantile([d["newly_complete_cases"] for d in draws], .05)),
                                                   float(np.quantile([d["newly_complete_cases"] for d in draws], .95))],
            }
            random_mean = random_results[f"budget={budget}:fraction={fraction:.2f}"]["metrics_mean"]
            result_by_policy["random"] = {**random_mean, "fraction": fraction,
                "population_action_budget": k, "random_repetitions": random_repetitions,
                "newly_complete_cases_q05_q95": random_results[f"budget={budget}:fraction={fraction:.2f}"][
                    "newly_complete_cases_q05_q95"],
                "exact_expected_outcome": _tie_averaged_policy_outcome([0.0] * len(ids), cases, k)}
            oracle_row = result_by_policy["retrospective_oracle"]
            oracle_support = int(oracle_row["additional_annotated_support_passages_recovered"])
            for policy_row in result_by_policy.values():
                if policy_row.get("budget_matched", True):
                    policy_row["share_of_oracle_annotated_support_recovered"] = (
                        float(policy_row["additional_annotated_support_passages_recovered"]) / oracle_support
                        if oracle_support else None)
                    policy_row["regret_newly_complete_cases_vs_oracle"] = (
                        int(oracle_row["newly_complete_cases"]) - int(policy_row["newly_complete_cases"]))
                else:
                    policy_row["share_of_oracle_annotated_support_recovered"] = None
                    policy_row["regret_newly_complete_cases_vs_oracle"] = None
            if fraction == 0.25:
                per_policy[str(fraction)] = result_by_policy
            curve_rows[str(fraction)] = result_by_policy
        curves[str(budget)] = curve_rows
        policy_results[str(budget)] = per_policy
        seeds: dict[str, Any] = {}
        if budget == primary_budget:
            for policy, values in score_maps.items():
                vals = []
                for tie_seed in range(tie_seeds):
                    chosen = _selected_indices(ids, [values[qid] for qid in ids],
                                               _population_budget(.25, len(ids)), policy, seed + tie_seed)
                    vals.append(_policy_outcome(chosen, cases, len(ids), initial_complete))
                seeds[policy] = {"seeds": tie_seeds,
                    "tie_averaged_expected_outcome": _tie_averaged_policy_outcome(
                        [values[qid] for qid in ids], cases, _population_budget(.25, len(ids))),
                    "newly_complete_cases_min_max": [min(v["newly_complete_cases"] for v in vals),
                                                     max(v["newly_complete_cases"] for v in vals)],
                    "mean_recovered_support_min_max": [min(v["additional_annotated_support_passages_recovered"] for v in vals),
                                                        max(v["additional_annotated_support_passages_recovered"] for v in vals)]}
            tie_sensitivity = seeds

    # Reconstruct selection within each source-group bootstrap sample; predictions remain OOF.
    b3 = [outcomes_by_budget[primary_budget][qid] for qid in ids]
    groups: dict[str, list[int]] = {}
    for idx, qid in enumerate(ids):
        groups.setdefault(group[qid], []).append(idx)
    group_ids = list(groups)
    bootstrap_rng = np.random.default_rng(seed + 1000)
    comparison_pairs = (("structured_uncertainty", "random"),
        ("unmet_requirement_rule", "random"), ("structured_uncertainty", "retrieval_only_uncertainty"),
        ("structured_expected_benefit", "structured_uncertainty"),
        ("structured_expected_benefit", "retrieval_only_expected_benefit"))
    bootstrap_diffs: dict[str, list[float]] = {f"{left}_minus_{right}": [] for left, right in comparison_pairs}
    primary_k = _population_budget(.25, len(ids))
    for rep in range(bootstrap_resamples):
        sampled_groups = bootstrap_rng.choice(group_ids, size=len(group_ids), replace=True)
        samples: list[tuple[int, str]] = []
        for group_occurrence, group_id in enumerate(sampled_groups):
            samples.extend((index, f"{ids[index]}#{group_occurrence}") for index in groups[str(group_id)])
        if not samples:
            continue
        k = _population_budget(.25, len(samples))
        def value_for(policy: str, idx: int) -> float:
            return score_maps[policy][ids[idx]]
        policy_scores: dict[str, float] = {}
        for left, right in comparison_pairs:
            for policy in (left, right):
                if policy in policy_scores or policy == "random":
                    continue
                sample_scores = [value_for(policy, idx) for idx, _ in samples]
                sample_rows = [b3[idx] for idx, _ in samples]
                expected = _tie_averaged_policy_outcome(sample_scores, sample_rows, k, len(samples))
                policy_scores[policy] = float(expected["newly_complete_cases_per_100_unique_passages"])
        sample_rows = [b3[idx] for idx, _ in samples]
        random_expected = _tie_averaged_policy_outcome([0.0] * len(samples), sample_rows, k, len(samples))
        policy_scores["random"] = float(random_expected["newly_complete_cases_per_100_unique_passages"])
        for left, right in comparison_pairs:
            bootstrap_diffs[f"{left}_minus_{right}"].append(policy_scores[left] - policy_scores[right])
    def observed_rate_per_100(policy: str) -> float:
        scores = [0.0] * len(ids) if policy == "random" else [score_maps[policy][qid] for qid in ids]
        expected = _tie_averaged_policy_outcome(scores, b3, primary_k)
        return float(expected["newly_complete_cases_per_100_unique_passages"])

    paired_comparisons: dict[str, Any] = {}
    for left, right in comparison_pairs:
        name = f"{left}_minus_{right}"
        differences = bootstrap_diffs[name]
        paired_comparisons[name] = {
            "difference_new_complete_per_100_unique_passages": observed_rate_per_100(left) - observed_rate_per_100(right),
            "group_bootstrap_ci95": [float(np.quantile(differences, .025)), float(np.quantile(differences, .975))],
            "valid_resamples": len(differences), "resamples": bootstrap_resamples, "seed": seed + 1000}

    # Within-fold rankings avoid cross-fold score scale comparisons.
    fold_lookup = {str(row["question_id"]): int(row["fold"]) for row in _load_jsonl(existing_oof_path)
                   if row.get("model") == "retrieval_only"}
    fold_local: dict[str, Any] = {}
    for policy in ("retrieval_only_uncertainty", "structured_uncertainty", "raw_supported_fraction",
                   "structured_expected_benefit"):
        fold_selected_indices: list[int] = []
        fold_probabilities = [0.0] * len(ids)
        folds = sorted(set(fold_lookup.values()))
        quotas = {fold: math.floor(.25 * sum(fold_lookup[qid] == fold for qid in ids)) for fold in folds}
        remaining = primary_k - sum(quotas.values())
        ranked_remainders = sorted(folds, key=lambda fold: (-(.25 * sum(fold_lookup[qid] == fold for qid in ids) - quotas[fold]), fold))
        for fold in ranked_remainders[:remaining]:
            quotas[fold] += 1
        for fold in folds:
            fold_ids = [qid for qid in ids if fold_lookup[qid] == fold]
            fold_scores = [score_maps[policy][qid] for qid in fold_ids]
            fold_selected_indices.extend(ids.index(fold_ids[index]) for index in _selected_indices(
                fold_ids, fold_scores, quotas[fold], policy, seed))
            local_probability = _selection_probabilities(fold_scores, quotas[fold])
            for local_index, probability in enumerate(local_probability):
                fold_probabilities[ids.index(fold_ids[local_index])] = probability
        fold_local[policy] = {"folds": len(folds), "selected": len(fold_selected_indices),
                              "single_seed_outcome": _policy_outcome(fold_selected_indices, b3, len(ids), initial_complete),
                              "tie_averaged_expected_outcome": _weighted_policy_outcome(fold_probabilities, b3)}

    result = {"schema_version": ALLOCATION_SCHEMA, "population": "138 development questions only",
        "primary_action": {"additional_passages_per_selected_case": 3, "population_fraction": .25,
                           "allocation_count": primary_k, "rounding": "floor(fraction * N)"},
        "policies": ["no_additional", "retrieve_everyone_reference", "random", "retrieval_only_uncertainty",
                     "structured_uncertainty", "unmet_requirement_rule", "retrieval_only_expected_benefit",
                     "structured_expected_benefit", "retrospective_oracle"],
        "policy_curves_by_action_passage_budget": curves, "primary_25_percent": policy_results,
        "random_repetition_summaries": random_results, "tie_breaking_sensitivity": tie_sensitivity,
        "paired_primary_comparisons": paired_comparisons, "fold_local_ranking_sensitivity": fold_local,
        "retrieval_everyone_reference": {str(budget): _policy_outcome(list(range(len(ids))),
            [outcomes_by_budget[budget][qid] for qid in ids], len(ids),
            sum(int(bool(outcomes_by_budget[budget][qid]["complete_support_initial"])) for qid in ids))
            for budget in ACTION_BUDGETS},
        "no_additional_reference": {"initial_complete_cases": initial_complete,
            "initial_mean_support_recall": float(np.mean([outcomes_by_budget[primary_budget][qid]["initial_support_recall"] for qid in ids]))},
        "action_benefit_feature_sources": "fixed grouped out-of-fold development predictions only",
        "gold_labels_used_for_allocation": False,
        "retrospective_oracle_is_not_operational": True,
        "bootstrap": {"source_document_grouped": True, "resamples": bootstrap_resamples, "seed": seed + 1000,
                      "conditions_on_oof_predictions": True}}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
