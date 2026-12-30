"""Typed UA-003 uncertainty observations and inference-time feature extraction."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .evaluation_runner import normalize_answer
from .investigator import InvestigationResult

UNCERTAINTY_OBSERVATION_SCHEMA_VERSION = "ua003a-observation-v3"
UNCERTAINTY_FEATURE_VERSION = "ua003d-features-v5"
FAILURE_CLASSIFICATION_VERSION = "ua003d-failure-classification-v2"
SELF_CONFIDENCE_FIELD = "self_reported_probability_correct"

FEATURE_ALLOWLIST: Mapping[str, tuple[str, ...]] = {
    "A_retrieval_only": (
        "retrieved_passage_count", "unique_source_document_count", "bm25_top_score",
        "bm25_mean_score", "bm25_score_std", "bm25_top_two_margin", "bm25_relative_decay",
        "question_term_coverage", "query_evidence_lexical_overlap", "mean_evidence_word_count",
        "evidence_redundancy_jaccard", "source_document_concentration",
    ),
    "B_single_answer": (
        "candidate_available", "decision_claim_count", "candidate_answer_word_count", "candidate_answer_char_count", "citation_count",
        "valid_citation_count", "visible_citation_count", "citation_source_diversity",
        "citation_coverage_of_acquired_evidence", "answer_evidence_lexical_overlap",
        "answer_cited_evidence_lexical_overlap", "question_answer_lexical_overlap",
        "answer_contains_number", "answer_validation_valid", "primary_validation_status",
        "candidate_citation_validation_status", "accepted_answer_citation_count",
        "accepted_answer_citation_source_diversity", "accepted_answer_citation_coverage",
        "self_reported_probability_correct",
        "self_reported_confidence_status", "self_reported_confidence_applicable",
        "model_reported_uncertainty_category",
    ),
    "C_repeated_generation": (
        "sample_requested_count", "sample_successful_count", "valid_candidate_count",
        "distinct_normalized_answer_count", "primary_answer_agreement_fraction",
        "most_common_answer_frequency", "pairwise_lexical_agreement", "answer_entropy_bits",
        "answer_entropy_normalized", "answer_disagreement_rate", "sample_abstention_rate",
        "sample_invalid_output_rate", "consistency_effective_sample_count",
    ),
    "D_semantic_assessment": (),
}

INFERENCE_FEATURE_NAMES = frozenset(
    name for group, names in FEATURE_ALLOWLIST.items() if group != "D_semantic_assessment" for name in names
)


@dataclass(frozen=True)
class CorrectnessAssessment:
    status: str
    method: str
    provenance: str
    explanation: str | None = None


@dataclass(frozen=True)
class EvidenceSupportAssessment:
    annotation_status: str
    acquired_positive_support_recall: float | None
    visible_positive_support_recall: float | None
    complete_support_acquired: bool | None
    complete_support_visible: bool | None
    answerable_from_complete_corpus: bool | None = None
    answerable_from_acquired_evidence: str = "not_independently_assessed"
    answerable_from_model_visible_evidence: str = "not_independently_assessed"
    semantic_sufficiency: str = "not_assessed"


@dataclass(frozen=True)
class UncertaintyObservation:
    schema_version: str
    feature_version: str
    label_version: str
    question_id: str
    source_question_id: str | None
    case_category: str | None
    dataset_id: str
    dataset_version: str
    partition: str
    execution_configuration: Mapping[str, Any]
    model_identity: Mapping[str, Any]
    evidence_snapshot_sha256: str | None
    primary_result: Mapping[str, Any]
    model_reported_uncertainty: Mapping[str, Any] | None
    repeated_samples: tuple[Mapping[str, Any], ...]
    inference_features: Mapping[str, Mapping[str, Any]]
    lexical_labels: Mapping[str, Any]
    correctness_assessment: CorrectnessAssessment
    evidence_support: EvidenceSupportAssessment
    assignment_status: str
    failure: Mapping[str, Any] | None = None


def validate_reported_confidence(value: object, *, field_present: bool = True) -> tuple[float | None, str]:
    """Accept only finite numeric probabilities; never coerce or clamp invalid values."""
    if not field_present or value is None:
        return None, "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "invalid_type"
    if not math.isfinite(float(value)):
        return None, "non_finite"
    if not 0.0 <= float(value) <= 1.0:
        return None, "out_of_range"
    return float(value), "valid_uncalibrated_self_report"


def _invalid_claim_or_citation(raw_output: str | None, aliases: Sequence[str]) -> bool:
    """Recognize parsed claims rejected because their citation fields are unusable."""
    if not raw_output:
        return False
    try:
        envelope = json.loads(raw_output)
        content: object = envelope
        if isinstance(envelope, Mapping):
            message = envelope.get("message")
            if isinstance(message, Mapping):
                content = message.get("content", envelope)
        payload = json.loads(content) if isinstance(content, str) else content
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(payload, Mapping) or not isinstance(payload.get("claims"), list):
        return False
    claims = payload["claims"]
    if not claims:
        return False
    known_aliases = set(aliases)
    for claim in claims:
        if not isinstance(claim, Mapping) or not isinstance(claim.get("text"), str) or not claim["text"].strip():
            return True
        refs = claim.get("evidence_aliases")
        if not isinstance(refs, list) or not refs or not all(isinstance(ref, str) for ref in refs):
            return True
        if known_aliases and any(ref not in known_aliases for ref in refs):
            return True
    return False


def structural_candidate_status(answer: object, question: str | None = None,
                                visible_aliases: Sequence[str] = ()) -> str:
    """Classify observable candidate shape without making a semantic correctness judgment."""
    if answer is None:
        return "null_candidate"
    if not isinstance(answer, str) or not answer.strip():
        return "blank_candidate"
    if question is not None and normalize_answer(answer) == normalize_answer(question):
        return "question_echo"
    aliases = tuple(dict.fromkeys(alias for alias in visible_aliases if isinstance(alias, str) and alias))
    if aliases:
        alias_pattern = "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
        separator = r"[\s,;:.!?/|&()\[\]{}-]+"
        edge_punctuation = r"[\s,;:.!?/|&()\[\]{}-]*"
        alias_only = rf"{edge_punctuation}(?:{alias_pattern})(?:{separator}(?:{alias_pattern}))*{edge_punctuation}"
        if re.fullmatch(alias_only, answer, flags=re.IGNORECASE):
            return "bare_evidence_alias"
    return "structurally_valid"


def is_structural_candidate(answer: object, question: str | None = None,
                            visible_aliases: Sequence[str] = ()) -> bool:
    """Whether text has a nonempty, non-echo answer shape rather than a visible bare alias."""
    return structural_candidate_status(answer, question, visible_aliases) == "structurally_valid"


def _trace_evidence_aliases(result: InvestigationResult) -> tuple[str, ...]:
    for event in reversed(result.trace.events):
        if event.reasoning_alias_map:
            return tuple(alias for alias, _ in event.reasoning_alias_map)
    return ()


def primary_validation_status(result: InvestigationResult, question: str | None = None) -> str:
    """Report observed response validation separately from the final decision."""
    provisional = result.provisional_candidate or {}
    aliases = _trace_evidence_aliases(result)
    if isinstance(provisional, Mapping):
        recommendation = provisional.get("recommended_action")
        recommendation = getattr(recommendation, "value", recommendation)
        if recommendation is None and provisional.get("confidence_status") == "not_requested":
            structure = structural_candidate_status(provisional.get("answer"), question, aliases)
            if structure != "structurally_valid":
                return f"candidate_observation_{structure}"
            if provisional.get("citation_status") in {"invalid", "missing"}:
                return "invalid_citation_or_claim_validation"
            return "candidate_observation_valid"
        if recommendation == "ACT" and not is_structural_candidate(provisional.get("answer"), question, aliases):
            return "application_rejected_candidate"
    if isinstance(provisional, Mapping) and isinstance(provisional.get("answer"), str):
        if provisional.get("citation_status") in {"invalid", "missing"}:
            return "invalid_citation_or_claim_validation"
    events = [event for event in result.trace.events if event.event == "model_call"]
    if not events:
        if int(result.resource_usage.get("pre_execution_rejections", 0) or 0) > 0:
            return "pre_execution_rejected"
        return "unavailable_validation"
    event = events[-1]
    if event.provider_invoked is not True:
        return "pre_execution_rejected"
    if event.validation_outcome == "provider_failure" or event.provider_response_received is False:
        return "provider_failure"
    if event.validation_outcome == "valid":
        for claim in result.claims:
            if (claim.citation_ids_valid is False or claim.citations_visible is False
                    or (claim.citations_present is True and not claim.references)):
                return "invalid_citation_or_claim_validation"
        if result.decision == "ACT":
            return "valid_act"
        if result.decision == "DEFER":
            return "valid_defer"
        return "valid_other_decision"
    if event.validation_outcome == "invalid":
        known_aliases = [pair[0] for pair in event.reasoning_alias_map if len(pair) >= 2]
        if _invalid_claim_or_citation(event.raw_model_output, known_aliases):
            return "invalid_citation_or_claim_validation"
        return "invalid_structured_output"
    return "unavailable_validation"


def _word_tokens(value: str) -> list[str]:
    return normalize_answer(value).split()


def _overlap(left: str, right: str) -> float | None:
    a, b = set(_word_tokens(left)), set(_word_tokens(right))
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def _document_identity(reference: Mapping[str, Any]) -> str:
    record_key = str(reference.get("record_key", ""))
    document_id = record_key.split("::sentence:", 1)[0]
    return document_id or f"{reference.get('source', '')}:{record_key}"


def _reference_identity(reference: Mapping[str, Any]) -> tuple[Any, ...]:
    return (reference.get("source"), reference.get("record_key"), reference.get("field"),
            reference.get("dataset_version"), reference.get("snapshot"))


def consistency_features(
    primary_answer: str | None,
    samples: Sequence[Mapping[str, Any]],
    *,
    question: str | None = None,
    visible_aliases: Sequence[str] = (),
) -> dict[str, Any]:
    """Measure lexical variation among valid candidate answers only."""
    normalized: list[str] = []
    decisions: list[str] = []
    successful = 0
    invalid = 0
    for sample in samples:
        if sample.get("provider_response_received") is True and sample.get("validation_outcome") == "valid":
            successful += 1
        if sample.get("validation_outcome") == "invalid":
            invalid += 1
        decision = sample.get("model_recommended_action")
        if not isinstance(decision, str):
            decision = sample.get("decision")
        if isinstance(decision, str):
            decisions.append(decision)
        provisional = sample.get("provisional_candidate")
        provisional_answer = provisional.get("answer") if isinstance(provisional, Mapping) else None
        answer = provisional_answer if isinstance(provisional_answer, str) else sample.get("answer")
        if ((sample.get("candidate_usable") is True or decision == "ACT")
                and isinstance(answer, str) and is_structural_candidate(answer, question, visible_aliases)):
            key = normalize_answer(answer)
            if key:
                normalized.append(key)
    valid_answers = ([normalize_answer(primary_answer)] if isinstance(primary_answer, str)
                     and is_structural_candidate(primary_answer, question, visible_aliases) else []) + normalized
    valid_answers = [answer for answer in valid_answers if answer]
    counts = Counter(valid_answers)
    n = len(valid_answers)
    distinct = len(counts)
    entropy: float | None
    normalized_entropy: float | None
    primary_agreement: float | None
    pairwise: float | None
    most_common_frequency: float | None
    if n >= 2:
        probabilities = [count / n for count in counts.values()]
        entropy = -sum(p * math.log2(p) for p in probabilities)
        normalized_entropy = entropy / math.log2(distinct) if distinct > 1 else 0.0
        primary_key = normalize_answer(primary_answer) if isinstance(primary_answer, str) else ""
        primary_agreement = (sum(answer == primary_key for answer in normalized) / len(normalized)
                             if normalized and primary_key else None)
        pair_total = n * (n - 1) // 2
        pair_equal = sum(1 for i in range(n) for j in range(i + 1, n) if valid_answers[i] == valid_answers[j])
        pairwise = pair_equal / pair_total if pair_total else None
        most_common_frequency = max(counts.values()) / n
    else:
        entropy = normalized_entropy = primary_agreement = pairwise = most_common_frequency = None
    attempt_count = len(samples)
    valid_structured = sum(sample.get("validation_outcome") == "valid" for sample in samples)
    return {
        "sample_requested_count": attempt_count,
        "sample_successful_count": successful,
        "valid_candidate_count": n,
        "distinct_normalized_answer_count": distinct if n else None,
        "primary_answer_agreement_fraction": primary_agreement,
        "most_common_answer_frequency": most_common_frequency,
        "pairwise_lexical_agreement": pairwise,
        "answer_entropy_bits": entropy,
        "answer_entropy_normalized": normalized_entropy,
        "answer_disagreement_rate": (1.0 - pairwise) if pairwise is not None else None,
        "sample_abstention_rate": (sum(decision == "DEFER" for decision in decisions) / valid_structured
                                    if valid_structured else None),
        "sample_invalid_output_rate": invalid / attempt_count if attempt_count else None,
        "consistency_effective_sample_count": n,
    }


def extract_inference_features(
    question: str,
    result: InvestigationResult,
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract only question, evidence, primary output, and repeated-call features."""
    evidence = list(result.evidence)
    passages = [str(item.get("content", "")) for item in evidence]
    scores = [float(item["retrieval_score"]) for item in evidence
              if isinstance(item.get("retrieval_score"), (int, float))]
    refs = [item.get("reference", {}) for item in evidence if isinstance(item.get("reference"), Mapping)]
    source_counts = Counter(_document_identity(ref) for ref in refs if ref.get("record_key"))
    terms = set(_word_tokens(question))
    evidence_terms = set(_word_tokens(" ".join(passages)))
    score_std: float | None = None
    mean: float | None = None
    if scores:
        mean = sum(scores) / len(scores)
        score_std = math.sqrt(sum((score - mean) ** 2 for score in scores) / len(scores))
    else:
        mean = None
    ordered_scores = sorted(scores, reverse=True)
    margin: float | None = None
    relative_decay: float | None = None
    if len(ordered_scores) >= 2 and ordered_scores[0] != 0:
        margin = ordered_scores[0] - ordered_scores[1]
        relative_decay = (ordered_scores[0] - ordered_scores[-1]) / ordered_scores[0]
    else:
        margin = relative_decay = None
    overlaps = [_overlap(passages[i], passages[j]) for i in range(len(passages)) for j in range(i + 1, len(passages))]
    overlaps = [value for value in overlaps if value is not None]
    candidate_info = result.provisional_candidate or {}
    candidate_answer = candidate_info.get("answer") if isinstance(candidate_info, Mapping) else None
    visible_aliases = _trace_evidence_aliases(result)
    has_provisional = is_structural_candidate(candidate_answer, question, visible_aliases)
    answer = candidate_answer if has_provisional else result.answer
    claims = list(result.claims)
    accepted_citation_refs = [reference for claim in claims for reference in claim.references]
    citation_refs = accepted_citation_refs
    candidate_citation_status = (candidate_info.get("citation_status") if isinstance(candidate_info, Mapping)
                                 else None)
    if has_provisional:
        alias_map: dict[str, str] = {}
        model_events = [event for event in result.trace.events if event.event == "model_call"]
        alias_events = [event for event in result.trace.events if event.reasoning_alias_map]
        if alias_events:
            alias_map = {str(alias): str(evidence_id) for alias, evidence_id in alias_events[-1].reasoning_alias_map}
        requested_ids = [str(value) for value in candidate_info.get("citation_ids", ())]
        visible_ids = set(model_events[-1].visible_evidence_ids) if model_events else set()
        candidate_refs = []
        for item in evidence:
            evidence_id = str(item.get("evidence_id", ""))
            if evidence_id in {alias_map.get(alias, alias) for alias in requested_ids} and evidence_id in visible_ids:
                raw_reference = item.get("reference")
                if isinstance(raw_reference, Mapping):
                    from .contracts import EvidenceReference
                    try:
                        candidate_refs.append(EvidenceReference(
                            source=str(raw_reference["source"]), record_key=str(raw_reference["record_key"]),
                            field=str(raw_reference["field"]), dataset_version=str(raw_reference["dataset_version"]),
                            snapshot=raw_reference.get("snapshot"), as_of=raw_reference.get("as_of"),
                            lineage=tuple(raw_reference.get("lineage", ())),
                        ))
                    except (KeyError, TypeError, ValueError):
                        continue
        citation_refs = candidate_refs
    cited_sources = {_document_identity({
        "source": reference.source, "record_key": reference.record_key,
    }) for reference in citation_refs}
    cited_contents = [str(item.get("content", "")) for item in evidence
                      if any(_reference_identity(asdict(reference))
                             == _reference_identity(item.get("reference", {})) for reference in citation_refs)]
    visible_citations = [reference for claim in claims if claim.citations_visible for reference in claim.references]
    unique_sources = len(source_counts)
    group_a = {
        "retrieved_passage_count": len(evidence),
        "unique_source_document_count": unique_sources,
        "bm25_top_score": max(scores) if scores else None,
        "bm25_mean_score": mean,
        "bm25_score_std": score_std,
        "bm25_top_two_margin": margin,
        "bm25_relative_decay": relative_decay,
        "question_term_coverage": len(terms & evidence_terms) / len(terms) if terms else None,
        "query_evidence_lexical_overlap": _overlap(question, " ".join(passages)),
        "mean_evidence_word_count": (sum(len(_word_tokens(text)) for text in passages) / len(passages)
                                     if passages else None),
        "evidence_redundancy_jaccard": sum(float(value) for value in overlaps if value is not None) / len(overlaps)
        if overlaps else None,
        "source_document_concentration": max(source_counts.values()) / len(refs) if refs else None,
    }
    validation_status = primary_validation_status(result, question)
    group_b = {
        "candidate_available": bool(answer) and (has_provisional or result.decision == "ACT"),
        "decision_claim_count": len(claims),
        "candidate_answer_word_count": len(_word_tokens(answer or "")) if answer else None,
        "candidate_answer_char_count": len(answer) if answer else None,
        "citation_count": len(candidate_info.get("citation_ids", ())) if has_provisional else len(citation_refs),
        "valid_citation_count": (len(citation_refs)
                                 if has_provisional and candidate_citation_status == "valid_visible"
                                 else sum(_reference_identity(asdict(reference)) in {
                                     _reference_identity(ref) for ref in refs
                                 } for reference in citation_refs)),
        "visible_citation_count": (len(citation_refs)
                                   if has_provisional and candidate_citation_status == "valid_visible"
                                   else len(visible_citations)),
        "citation_source_diversity": len(cited_sources),
        "citation_coverage_of_acquired_evidence": len({_reference_identity(asdict(reference))
                                                        for reference in citation_refs}) / len(evidence)
        if evidence else None,
        "answer_evidence_lexical_overlap": _overlap(answer or "", " ".join(passages)) if answer else None,
        "answer_cited_evidence_lexical_overlap": _overlap(answer or "", " ".join(cited_contents))
        if answer and cited_contents else None,
        "question_answer_lexical_overlap": _overlap(question, answer or "") if answer else None,
        "answer_contains_number": bool(re.search(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?(?!\w)", answer or ""))
        if answer else None,
        "answer_validation_valid": (True if validation_status.startswith("valid_") else
                                     False if validation_status.startswith(("invalid_", "application_rejected")) else None),
        "primary_validation_status": validation_status,
        "candidate_citation_validation_status": candidate_citation_status if has_provisional else "not_applicable",
        "accepted_answer_citation_count": len(accepted_citation_refs),
        "accepted_answer_citation_source_diversity": len({_document_identity({
            "source": reference.source, "record_key": reference.record_key,
        }) for reference in accepted_citation_refs}),
        "accepted_answer_citation_coverage": (len({_reference_identity(asdict(reference))
            for reference in accepted_citation_refs}) / len(evidence) if evidence else None),
        "self_reported_probability_correct": None,
        "self_reported_confidence_status": "unavailable",
    }
    uncertainty = result.model_reported_uncertainty or {}
    value, confidence_status = validate_reported_confidence(
        candidate_info.get("confidence") if has_provisional else uncertainty.get("self_reported_probability_correct"),
        field_present=("confidence" in candidate_info if has_provisional
                       else "self_reported_probability_correct" in uncertainty),
    )
    if has_provisional and candidate_info.get("confidence_status") == "not_requested":
        value = None
        confidence_status = "not_requested"
    confidence_applicable = bool(answer) if has_provisional else result.decision == "ACT" and bool(answer)
    if has_provisional and candidate_info.get("confidence_status") == "not_requested":
        confidence_applicable = False
    if not confidence_applicable and confidence_status != "not_requested":
        value = None
        confidence_status = "not_applicable_no_candidate"
    group_b["self_reported_probability_correct"] = value
    group_b["self_reported_confidence_status"] = confidence_status
    group_b["self_reported_confidence_applicable"] = confidence_applicable
    category = uncertainty.get("category")
    group_b["model_reported_uncertainty_category"] = category if isinstance(category, str) and category else None
    group_c = consistency_features(answer, samples, question=question, visible_aliases=visible_aliases)
    return {"A_retrieval_only": group_a, "B_single_answer": group_b,
            "C_repeated_generation": group_c, "D_semantic_assessment": {"status": "not_implemented"}}


def validate_feature_allowlist(features: Mapping[str, Mapping[str, Any]]) -> None:
    """Ensure serialized predictive features cannot silently acquire label fields."""
    unexpected = {
        name for group, values in features.items() if group != "D_semantic_assessment"
        for name in values if name not in INFERENCE_FEATURE_NAMES
    }
    if unexpected:
        raise ValueError(f"Feature not in the inference allowlist: {', '.join(sorted(unexpected))}")
