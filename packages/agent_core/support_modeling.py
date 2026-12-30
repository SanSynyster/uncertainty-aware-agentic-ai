"""Development-only grouped models for annotated evidence-support coverage."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_SCHEMA = "ua003a-retrieval-group-a-v1"
TARGET = "complete_support_visible"
SINGLE_SCORE = ("bm25_top_score",)
COMPACT_FEATURES = (
    "bm25_top_score", "bm25_top_two_margin", "question_term_coverage",
    "unique_source_document_count", "mean_evidence_word_count", "evidence_redundancy_jaccard",
)


def _union_groups(rows: list[Mapping[str, Any]], corpus_dir: Path) -> dict[str, str]:
    """Group questions sharing a supplied source-document title."""
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    first: dict[str, int] = {}
    for index, row in enumerate(rows):
        qid = str(row["question_id"])
        name = hashlib.sha256(qid.encode()).hexdigest()[:20] + ".json"
        path = corpus_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Full corpus snapshot missing for {qid}: {path}")
        docs = json.loads(path.read_text(encoding="utf-8"))
        titles = {str(doc["id"]).split("::sentence:", 1)[0].casefold().strip()
                  for doc in docs if isinstance(doc, dict) and isinstance(doc.get("id"), str)}
        for title in titles:
            if title in first:
                union(index, first[title])
            else:
                first[title] = index
    return {str(row["question_id"]): str(find(i)) for i, row in enumerate(rows)}


def _matrix(rows: list[Mapping[str, Any]], features: tuple[str, ...]) -> np.ndarray:
    values = []
    for row in rows:
        group = row["inference_features"]["A_retrieval_only"]
        values.append([float(group[name]) for name in features])
    return np.asarray(values, dtype=float)


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probability, 1e-7, 1 - 1e-7)
    return {"auroc": float(roc_auc_score(y, probability)),
            "average_precision": float(average_precision_score(y, probability)),
            "brier_score": float(brier_score_loss(y, probability)),
            "log_loss": float(log_loss(y, clipped, labels=[0, 1]))}


def _constant_discrimination(y: np.ndarray) -> dict[str, float]:
    """Ranking metrics for one genuinely constant score, independent of folds."""
    return {"auroc": 0.5, "average_precision": float(np.mean(y))}


def grouped_cv_splits(y: np.ndarray, groups: np.ndarray, *, n_splits: int = 5,
                      random_state: int = 37) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create reusable approximate-stratified folds that keep every group intact."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(np.zeros((len(y), 1)), y, groups))


def run_development_models(observations_path: Path, corpus_dir: Path, output_dir: Path,
                           *, random_state: int = 37) -> dict[str, Any]:
    """Run fixed-config outer grouped CV on development only; never opens calibration/test labels."""
    payload = json.loads(observations_path.read_text(encoding="utf-8"))
    all_rows = payload["observations"]
    rows = [row for row in all_rows if row.get("partition") == "development"]
    groups_by_id = _union_groups(rows, corpus_dir)
    ids = [str(row["question_id"]) for row in rows]
    groups = np.asarray([groups_by_id[qid] for qid in ids])
    y = np.asarray([int(row["evidence_support"][TARGET]) for row in rows], dtype=int)
    if len(rows) != 138 or int(y.sum()) != 57:
        raise ValueError(f"Unexpected development target distribution: n={len(rows)}, positive={int(y.sum())}")
    feature_names = tuple(sorted(rows[0]["inference_features"]["A_retrieval_only"]))
    feature_names = tuple(name for name in feature_names if name != "retrieved_passage_count")
    configs = {
        "single_score_logistic": SINGLE_SCORE,
        "compact_logistic": COMPACT_FEATURES,
        "compact_random_forest": COMPACT_FEATURES,
        "compact_gradient_boosting": COMPACT_FEATURES,
        "all_features_logistic": feature_names,
        "all_features_random_forest": feature_names,
        "all_features_gradient_boosting": feature_names,
    }
    matrices = {name: _matrix(rows, features) for name, features in configs.items()}
    folds = grouped_cv_splits(y, groups, n_splits=5, random_state=random_state)
    fold_id = np.full(len(rows), -1, dtype=int)
    for fold_no, (_, test_index) in enumerate(folds):
        fold_id[test_index] = fold_no
    prediction: dict[str, np.ndarray] = {}
    fold_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    coefficient_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    models: dict[str, tuple[str, str]] = {
        "single_score_logistic": ("logistic", "single_score_logistic"),
        "compact_logistic": ("logistic", "compact_logistic"),
        "compact_random_forest": ("forest", "compact_random_forest"),
        "compact_gradient_boosting": ("boost", "compact_gradient_boosting"),
        "all_features_logistic": ("logistic", "all_features_logistic"),
        "all_features_random_forest": ("forest", "all_features_random_forest"),
        "all_features_gradient_boosting": ("boost", "all_features_gradient_boosting"),
    }
    prevalence = float(y.mean())
    prediction["constant_prevalence"] = np.full(len(rows), prevalence)
    for fold_no, (train_index, test_index) in enumerate(folds):
        fold_results["constant_prevalence"].append({"fold": fold_no, "n": len(test_index),
                                                     **_metrics(y[test_index], np.full(len(test_index), y[train_index].mean()))})
        prediction["constant_prevalence"][test_index] = y[train_index].mean()
        for name, (kind, config_name) in models.items():
            features = configs[config_name]
            X = matrices[name]
            if kind == "logistic":
                estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=random_state))
            elif kind == "forest":
                estimator = RandomForestClassifier(n_estimators=200, max_depth=3, min_samples_leaf=5,
                                                   max_features=0.8, random_state=random_state)
            else:
                estimator = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=4,
                                                           learning_rate=0.05, l2_regularization=1.0,
                                                           min_samples_leaf=10, random_state=random_state)
            estimator.fit(X[train_index], y[train_index])
            probs = estimator.predict_proba(X[test_index])[:, 1]
            prediction.setdefault(name, np.full(len(rows), np.nan))[test_index] = probs
            fold_results[name].append({"fold": fold_no, "n": len(test_index), **_metrics(y[test_index], probs)})
            if kind in {"forest", "boost"}:
                importance = permutation_importance(estimator, X[test_index], y[test_index],
                    scoring="roc_auc", n_repeats=10, random_state=random_state + fold_no)
                for feature, mean, std in zip(features, importance.importances_mean,
                                              importance.importances_std, strict=True):
                    importance_rows.append({"model": name, "fold": fold_no, "feature": feature,
                                            "permutation_auroc_decrease": float(mean),
                                            "permutation_std": float(std)})
            if kind == "logistic":
                classifier = estimator.steps[1][1]
                for feature, coef in zip(features, classifier.coef_[0], strict=True):
                    coefficient_rows.append({"model": name, "fold": fold_no, "feature": feature,
                                             "standardized_coefficient": float(coef)})
    group_values = sorted(set(groups.tolist()))
    rng = np.random.default_rng(random_state)
    bootstrap: dict[str, list[dict[str, float]]] = defaultdict(list)
    comparisons = (("compact_logistic", "constant_prevalence"),
                   ("compact_random_forest", "compact_logistic"),
                   ("compact_gradient_boosting", "compact_logistic"),
                   ("all_features_logistic", "compact_logistic"))
    group_indices = {group: np.flatnonzero(groups == group) for group in group_values}
    for _ in range(1000):
        sampled_groups = rng.choice(group_values, size=len(group_values), replace=True)
        indices = np.concatenate([group_indices[group] for group in sampled_groups])
        if len(np.unique(y[indices])) < 2:
            continue
        for candidate_name, baseline_name in comparisons:
            candidate_metrics = _metrics(y[indices], prediction[candidate_name][indices])
            baseline_probability = prediction[baseline_name][indices]
            baseline_metrics = _metrics(y[indices], baseline_probability)
            if baseline_name == "constant_prevalence":
                baseline_metrics.update(_constant_discrimination(y[indices]))
            bootstrap[f"{candidate_name}-minus-{baseline_name}"].append({
                metric: candidate_metrics[metric] - baseline_metrics[metric]
                for metric in ("auroc", "average_precision", "brier_score", "log_loss")})
    paired_intervals: dict[str, Any] = {}
    for comparison, draws in bootstrap.items():
        candidate_name, baseline_name = comparison.split("-minus-")
        point_candidate = _metrics(y, prediction[candidate_name])
        baseline_probability = prediction[baseline_name]
        point_baseline = _metrics(y, baseline_probability)
        if baseline_name == "constant_prevalence":
            point_baseline.update(_constant_discrimination(y))
        paired_intervals[comparison] = {"valid_resamples": len(draws), "metrics": {}}
        for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
            values = np.asarray([draw[metric] for draw in draws])
            paired_intervals[comparison]["metrics"][metric] = {
                "difference": point_candidate[metric] - point_baseline[metric],
                "group_bootstrap_95pct": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]}
    summary: dict[str, Any] = {"schema_version": "ua003b-support-models-v1", "target": TARGET,
        "target_interpretation": "complete annotated reference support visible to primary model; not semantic sufficiency",
        "partition": "development only", "n": len(rows), "positives": int(y.sum()),
        "prevalence": prevalence, "feature_schema": FEATURE_SCHEMA,
        "observations_sha256": hashlib.sha256(observations_path.read_bytes()).hexdigest(),
        "scikit_learn_version": sklearn.__version__,
        "model_configurations": {"logistic": {"C": 1.0, "max_iter": 2000, "class_weight": None,
            "scaling": "StandardScaler inside each training fold"},
            "random_forest": {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 5,
                "max_features": 0.8, "class_weight": None},
            "gradient_boosting": {"implementation": "HistGradientBoostingClassifier", "max_iter": 60,
                "max_leaf_nodes": 4, "learning_rate": 0.05, "l2_regularization": 1.0,
                "min_samples_leaf": 10}},
        "feature_configurations": {name: list(features) for name, features in configs.items()},
        "constant_baseline": "training-fold positive prevalence", "cv": {"method": "StratifiedGroupKFold",
        "folds": 5, "shuffle": True, "random_state": random_state,
        "groups": len(set(groups)), "grouping": "connected components of shared source-document titles"},
        "models": {}, "paired_group_bootstrap": {"seed": random_state, "resamples_requested": 1000,
        "resampling_unit": "source-document connected component", "comparisons": paired_intervals,
        "limitation": "intervals condition on these out-of-fold predictions and omit model-training uncertainty"},
        "logistic_coefficients": coefficient_rows, "tree_permutation_importance": importance_rows}
    pred_rows = []
    for name, probs in prediction.items():
        overall = _metrics(y, probs)
        empirical_fold_metrics = dict(overall)
        if name == "constant_prevalence":
            overall.update(_constant_discrimination(y))
        strata: dict[str, Any] = {}
        for category in sorted({str(row.get("case_category", "unknown")).split("/", 1)[0] for row in rows}):
            indexes = np.asarray([i for i, row in enumerate(rows)
                                  if str(row.get("case_category", "unknown")).split("/", 1)[0] == category], dtype=int)
            stratum_metrics = (_metrics(y[indexes], probs[indexes])
                               if len(np.unique(y[indexes])) == 2 else None)
            if name == "constant_prevalence" and stratum_metrics is not None:
                # Fold-specific prevalence predictions remain appropriate for
                # proper scores, but are not a single constant ranking score.
                stratum_metrics.update(_constant_discrimination(y[indexes]))
            empirical_stratum = None
            if name == "constant_prevalence" and len(np.unique(y[indexes])) == 2:
                empirical_stratum = _metrics(y[indexes], probs[indexes])
            strata[category] = {"n": len(indexes), "positives": int(y[indexes].sum()),
                                "metrics": stratum_metrics,
                                "empirical_fold_specific_metrics": empirical_stratum}
        model_summary = {"pooled_oof": overall, "folds": fold_results[name], "by_question_type": strata}
        if name == "constant_prevalence":
            model_summary["empirical_fold_specific_pooled_metrics"] = empirical_fold_metrics
            model_summary["fold_averaged_discrimination"] = {
                metric: float(np.mean([fold[metric] for fold in fold_results[name]]))
                for metric in ("auroc", "average_precision")}
            model_summary["discrimination_definition"] = (
                "pooled_oof reports a theoretical constant score; empirical_fold_specific_pooled_metrics "
                "uses fold-trained prevalence predictions; fold_averaged_discrimination averages fold metrics")
        summary["models"][name] = model_summary
        for i, row in enumerate(rows):
            pred_rows.append({"question_id": ids[i], "fold": int(fold_id[i]), "target": int(y[i]),
                              "model": name, "probability": float(probs[i])})
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (output_dir / "oof_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in pred_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "logistic_coefficients.jsonl").open("w", encoding="utf-8") as f:
        for row in coefficient_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "tree_permutation_importance.jsonl").open("w", encoding="utf-8") as f:
        for row in importance_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return summary
