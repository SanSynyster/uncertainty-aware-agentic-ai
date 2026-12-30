"""Evaluation contracts and runner built directly around :class:`Investigator`."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .contracts import ResourceBudget
from .controller import ExecutionTrace, TraceEvent
from .evidence_context import format_source_sentence
from .investigator import InvestigationResult, Investigator
from .providers import LLMProvider

SCORING_VERSION = "ua002-scoring-v2"
LEGACY_SCORING_VERSION = "ua002-scoring-v1-legacy"
SUPPORT_METRIC_VERSION = "ua002-positive-support-v2"
FORCED_QUERY_RULE_VERSION = "question-evidence-content-terms-v2"


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    dataset_id: str
    dataset_version: str
    question: str
    corpus_ref: str
    documents: tuple[Mapping[str, str], ...]
    reference_answers: tuple[str, ...] | None = None
    answerable_from_complete_corpus: bool | None = None
    required_facts: tuple[str, ...] | None = None
    supporting_evidence_sets: tuple[tuple[str, ...], ...] | None = None
    category: str = "unclassified"
    expected_evidence_available: bool | None = None
    annotation_limitations: tuple[str, ...] = ()
    annotated_supporting_evidence: tuple[str, ...] | None = None


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    strategy: str
    initial_k: int
    follow_up_k: int = 5
    max_follow_ups: int = 0
    force_follow_up_once: bool = False


STRATEGIES = (
    StrategyConfig("fixed_small", "fixed", 3),
    StrategyConfig("fixed_large", "fixed", 10),
    StrategyConfig("model_directed_iterative", "iterative", 5, 5, 2),
    StrategyConfig("forced_follow_up_v2", "iterative", 5, 5, 1, True),
)


def load_case_dataset(path: Path) -> tuple[dict[str, Any], list[EvaluationCase]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("Dataset must contain metadata and a cases array")
    metadata = {key: value for key, value in payload.items() if key != "cases"}
    cases: list[EvaluationCase] = []
    for row in payload["cases"]:
        if not isinstance(row, dict):
            raise ValueError("Every evaluation case must be an object")
        docs = row.get("documents")
        if not isinstance(docs, list):
            raise ValueError(f"documents must be present for {row.get('case_id')}")
        support_value = row.get("supporting_evidence_sets")
        support = None if support_value is None else tuple(tuple(str(item) for item in group) for group in support_value)
        annotated_value = row.get("annotated_supporting_evidence")
        answer_value = row.get("reference_answers")
        facts_value = row.get("required_facts")
        cases.append(EvaluationCase(
            case_id=str(row.get("case_id", "")), dataset_id=str(metadata.get("dataset_id", "")),
            dataset_version=str(metadata.get("version", "")), question=str(row.get("question", "")),
            corpus_ref=str(row.get("corpus_ref", row.get("case_id", ""))),
            documents=tuple({"id": str(doc["id"]), "text": str(doc["text"])} for doc in docs),
            reference_answers=None if answer_value is None else tuple(str(item) for item in answer_value),
            answerable_from_complete_corpus=row.get("answerable_from_complete_corpus"),
            required_facts=None if facts_value is None else tuple(str(item) for item in facts_value),
            annotated_supporting_evidence=(None if annotated_value is None else tuple(str(item) for item in annotated_value)),
            supporting_evidence_sets=support, category=str(row.get("category", "unclassified")),
            expected_evidence_available=row.get("expected_evidence_available"),
            annotation_limitations=tuple(str(item) for item in row.get("annotation_limitations", [])),
        ))
    validate_cases(cases)
    return metadata, cases


def validate_cases(cases: Iterable[EvaluationCase]) -> None:
    rows = list(cases)
    ids = [case.case_id for case in rows]
    if not rows or any(not value.strip() for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Dataset requires non-empty unique case identifiers")
    for case in rows:
        if not case.dataset_id or not case.dataset_version or not case.question.strip() or not case.corpus_ref:
            raise ValueError(f"Required case metadata is missing for {case.case_id}")
        doc_ids = [doc["id"] for doc in case.documents]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError(f"Duplicate corpus document identity in {case.case_id}")
        if any(not doc_id or not text.strip() for doc_id, text in ((doc["id"], doc["text"]) for doc in case.documents)):
            raise ValueError(f"Corpus document id and text must be non-empty in {case.case_id}")
        if case.answerable_from_complete_corpus is True and case.reference_answers == ():
            raise ValueError(f"Answerable case has no reference answer: {case.case_id}")
        if case.supporting_evidence_sets is not None:
            known = set(doc_ids)
            if any(not group or not set(group) <= known for group in case.supporting_evidence_sets):
                raise ValueError(f"Supporting evidence reference is invalid in {case.case_id}")
        if case.annotated_supporting_evidence is not None and not set(case.annotated_supporting_evidence) <= set(doc_ids):
            raise ValueError(f"Annotated support reference is invalid in {case.case_id}")
        if case.required_facts is not None and any(not item.strip() for item in case.required_facts):
            raise ValueError(f"Required facts cannot be empty in {case.case_id}")
    signatures = [hashlib.sha256(json.dumps({"question": case.question,
                  "documents": list(case.documents), "answers": case.reference_answers,
                  "support": case.annotated_supporting_evidence}, sort_keys=True).encode()).hexdigest()
                  for case in rows]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Dataset contains duplicate case content")


def select_synthetic_pilot(cases: list[EvaluationCase], *, count: int = 24,
                           version: str = "UA-002-SYNTHETIC-24-v1",
                           exclude_case_ids: Iterable[str] = ()) -> tuple[list[EvaluationCase], dict[str, Any]]:
    quotas_by_count = {
        12: {"direct": 2, "multi_document": 2, "multi_hop": 2, "unanswerable": 2,
             "conflicting": 1, "distractor_heavy": 2, "partially_answerable": 1},
        24: {"direct": 4, "multi_document": 4, "multi_hop": 4, "unanswerable": 3,
             "conflicting": 3, "distractor_heavy": 3, "partially_answerable": 3},
    }
    if count not in quotas_by_count:
        raise ValueError("Synthetic pilot sample count must be 12 or 24")
    quotas = quotas_by_count[count]
    if any(not isinstance(case_id, str) or not case_id for case_id in exclude_case_ids):
        raise ValueError("Excluded case identities must be non-empty strings")
    excluded = set(exclude_case_ids)
    selected: list[EvaluationCase] = []
    manifest: dict[str, list[str]] = {}
    for category, quota in quotas.items():
        eligible = [case for case in cases if case.category == category and case.case_id not in excluded]
        eligible.sort(key=lambda case: (hashlib.sha256(f"{version}|{case.case_id}".encode()).hexdigest(), case.case_id))
        chosen = eligible[:quota]
        if len(chosen) != quota:
            raise ValueError(f"Synthetic dataset does not contain {quota} cases for {category}")
        selected.extend(chosen)
        manifest[category] = [case.case_id for case in chosen]
    selected.sort(key=lambda case: (case.category, hashlib.sha256(f"{version}|{case.case_id}".encode()).hexdigest()))
    return selected, {"version": version, "rule": "category quotas; ascending SHA256(version|case_id) within each category",
                      "category_case_ids": manifest, "excluded_prior_case_ids": sorted(excluded),
                      "count": len(selected)}


_ANSWER_TOKEN = re.compile(r"[+-]?\d+(?:\.\d+)?|[^\W\d_]+", flags=re.UNICODE)
_ARTICLES = {"a", "an", "the"}


def normalize_answer(value: str) -> str:
    """Scoring v2: preserve signed/decimal values, percentage units, word negation, and answer units."""
    normalized = value.casefold().replace("−", "-").replace("＋", "+").replace("%", " percent ")
    normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", normalized)
    tokens = _ANSWER_TOKEN.findall(normalized)
    return " ".join(token for token in tokens if token not in _ARTICLES)


def _model_json_payload(raw_output: str | None) -> dict[str, Any] | None:
    """Read bare fixture JSON or Ollama's {message: {content: JSON}} envelope."""
    if not raw_output:
        return None
    try:
        outer = json.loads(raw_output)
    except (TypeError, ValueError):
        return None
    if not isinstance(outer, dict):
        return None
    if isinstance(outer.get("decision"), str):
        return outer
    message = outer.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        return None
    try:
        generated = json.loads(message["content"])
    except (TypeError, ValueError):
        return None
    return generated if isinstance(generated, dict) and isinstance(generated.get("decision"), str) else None


def _lexical_fact_hit(answer: str, fact: str) -> bool:
    answer_tokens = normalize_answer(answer).split()
    fact_tokens = normalize_answer(fact).split()
    if not fact_tokens:
        return False
    for start in range(len(answer_tokens) - len(fact_tokens) + 1):
        if answer_tokens[start:start + len(fact_tokens)] != fact_tokens:
            continue
        preceding = answer_tokens[max(0, start - 3):start]
        following = answer_tokens[start + len(fact_tokens):start + len(fact_tokens) + 3]
        if any(token in {"not", "never", "no", "without", "neither"}
               for token in preceding + following):
            continue
        return True
    return False


def token_f1(prediction: str, reference: str) -> float:
    from collections import Counter
    pred, gold = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_case(case: EvaluationCase, result: InvestigationResult, strategy_name: str) -> dict[str, Any]:
    answer = result.answer
    prediction_available = result.decision == "ACT" and answer is not None
    answer_label_applicable = bool(case.reference_answers) and case.answerable_from_complete_corpus is not False
    answer_em_answered: bool | None = None
    answer_em_labeled_assignment: bool | None = None
    answer_f1: float | None = None
    if answer_label_applicable:
        answer_em_labeled_assignment = False
    if prediction_available and answer is not None and case.reference_answers and answer_label_applicable:
        answer_em_answered = any(normalize_answer(answer) == normalize_answer(ref) for ref in case.reference_answers)
        answer_em_labeled_assignment = answer_em_answered
        answer_f1 = max(token_f1(answer, ref) for ref in case.reference_answers)
    lexical_fact_coverage: float | None = None
    lexical_facts_all_present: bool | None = None
    if prediction_available and answer is not None and case.required_facts:
        hits = sum(_lexical_fact_hit(answer, fact) for fact in case.required_facts)
        lexical_fact_coverage = hits / len(case.required_facts)
        lexical_facts_all_present = hits == len(case.required_facts)
    def scored_identity(item: Mapping[str, Any]) -> str:
        canonical = item.get("canonical_passage_id")
        return str(canonical if isinstance(canonical, str) and canonical else item["reference"].get("record_key"))

    acquired = {scored_identity(item) for item in result.evidence}
    visible = {scored_identity(item) for item in result.evidence
               if item.get("model_visible_in_calls")}
    support_recall_initial = support_recall_acquired = support_recall_visible = None
    complete_annotated_support = None
    support_precision = None
    if case.annotated_supporting_evidence is None:
        support_annotation_status = "annotation_unavailable"
    elif case.answerable_from_complete_corpus is False:
        support_annotation_status = "no_applicable_positive_support"
    elif not case.annotated_supporting_evidence:
        support_annotation_status = "empty_support_requirements"
    else:
        annotated = set(case.annotated_supporting_evidence)
        support_recall_acquired = len(annotated & acquired) / len(annotated)
        support_recall_visible = len(annotated & visible) / len(annotated)
        initial_records = {scored_identity(item) for item in result.evidence
                           if item.get("acquired_in_round") == 1}
        support_recall_initial = len(annotated & initial_records) / len(annotated)
        complete_annotated_support = annotated <= acquired
        support_precision = len(annotated & acquired) / len(acquired) if acquired else 0.0
        support_annotation_status = (
            "complete_annotated_support_acquired" if complete_annotated_support
            else "partial_annotated_support_acquired" if support_recall_acquired > 0
            else "annotated_support_not_retrieved"
        )
    support_gain_follow_up = (
        support_recall_acquired - support_recall_initial
        if support_recall_acquired is not None and support_recall_initial is not None else None
    )
    complete_support_set = (
        any(set(group) <= acquired for group in case.supporting_evidence_sets)
        if case.supporting_evidence_sets else None
    )
    runtime_to_canonical = {str(item["reference"].get("record_key")): scored_identity(item)
                            for item in result.evidence}
    citation_refs = {runtime_to_canonical.get(str(ref.record_key), str(ref.record_key))
                     for claim in result.claims for ref in claim.references}
    citation_support_alignment = None
    if case.annotated_supporting_evidence is not None and result.claims:
        citation_support_alignment = max(
            len(citation_refs & set(case.annotated_supporting_evidence)) / len(set(case.annotated_supporting_evidence)),
            0.0,
        ) if case.annotated_supporting_evidence else None
    answered = result.decision == "ACT"
    abstained = result.decision == "DEFER" and result.reason_code not in {
        "reasoning_failure", "invalid_model_report", "generation_limit_truncated",
    }
    followup_events = [event for event in result.trace.events if event.event == "tool_call"]
    model_requested_follow_up_count = 0
    rejected_follow_up_requests = 0
    repeated_query_requests = 0
    seen_query_keys: set[str] = set()
    requested_query_keys: set[str] = set()
    # Direct-reader invocations use `answer_generation`; reasoning strategies
    # retain `model_call`. Count provider invocations once across both contracts.
    model_events = [event for event in result.trace.events
        if event.event == "model_call" or (event.event == "answer_generation" and event.provider_invoked is True)]
    model_decisions: list[dict[str, Any] | None] = []
    for event_index, event in enumerate(result.trace.events):
        if event.event == "tool_call" and event.query:
            seen_query_keys.add(normalize_answer(str(event.query)))
        if event.event != "model_call":
            continue
        raw_decision = _model_json_payload(event.raw_model_output)
        model_decisions.append(raw_decision)
        if raw_decision is None or raw_decision.get("decision") != "ACQUIRE_INFORMATION":
            continue
        model_requested_follow_up_count += 1
        later_events = result.trace.events[event_index + 1:]
        accepted = False
        for later in later_events:
            if later.event == "model_call" or later.event == "decision":
                break
            if later.event == "tool_call":
                accepted = True
                break
        if not accepted:
            rejected_follow_up_requests += 1
        requested = raw_decision.get("requested_evidence", [])
        if isinstance(requested, list):
            for query in requested:
                if not isinstance(query, str):
                    continue
                query_key = normalize_answer(query)
                if query_key and (query_key in seen_query_keys or query_key in requested_query_keys):
                    repeated_query_requests += 1
                requested_query_keys.add(query_key)
    executed_follow_up = len(followup_events) > 1
    last_model_payload = model_decisions[-1] if model_decisions else None
    last_model_decision = last_model_payload.get("decision") if last_model_payload else None
    measured_model_events = [event for event in model_events if event.token_usage_known]
    input_tokens_known = [event.input_tokens for event in model_events if event.input_tokens is not None]
    output_tokens_known = [event.output_tokens for event in model_events if event.output_tokens is not None]
    exact_match_yield = answer_em_labeled_assignment is True
    diagnostic: list[str] = []
    if support_annotation_status == "annotated_support_not_retrieved":
        diagnostic.append("missing_annotated_support")
    if support_recall_acquired == 1 and support_recall_visible is not None and support_recall_visible < 1:
        diagnostic.append("required_evidence_not_visible")
    if answer_em_answered is False and complete_support_set is True:
        diagnostic.append("complete_reference_support_with_lexically_mismatched_answer")
    if answer_em_answered is False and lexical_facts_all_present is False:
        diagnostic.append("required_fact_lexical_proxy_mismatch")
    if not answered and case.answerable_from_complete_corpus is True:
        diagnostic.append("unnecessary_abstention_or_execution_failure")
    if answered and case.answerable_from_complete_corpus is False:
        diagnostic.append("answer_on_unanswerable_case")
    if result.resource_usage.get("failed_provider_invocations", 0):
        diagnostic.append("provider_failure")
    if result.resource_usage.get("invalid_model_outputs", 0):
        diagnostic.append("invalid_model_output")
    if "budget" in result.reason_code:
        diagnostic.append("budget_termination")
    if len(followup_events) > 1 and not any(event.newly_acquired_evidence_count for event in followup_events[1:]):
        diagnostic.append("follow_up_without_evidence_gain")
    return {
        "scoring_version": SCORING_VERSION,
        "support_metric_version": SUPPORT_METRIC_VERSION,
        "assignment_status": "completed", "case_id": case.case_id, "dataset_id": case.dataset_id,
        "dataset_version": case.dataset_version, "category": case.category,
        "strategy": strategy_name, "question": case.question, "decision": result.decision,
        "reason_code": result.reason_code, "answer": answer,
        "answerable_from_complete_corpus": case.answerable_from_complete_corpus,
        "reference_answer_applicable": answer_label_applicable,
        "exact_match": answer_em_answered,
        "exact_match_answered": answer_em_answered,
        "exact_match_labeled_assignment": answer_em_labeled_assignment,
        "exact_match_answer_yield": exact_match_yield,
        "token_f1": answer_f1,
        "token_f1_denominator_eligible": answer_f1 is not None,
        "required_fact_lexical_phrase_coverage": lexical_fact_coverage,
        "required_facts_lexically_present": lexical_facts_all_present,
        "answer_coverage": answered, "selective_accuracy": answer_em_answered,
        "abstention": abstained,
        "model_selected_decision": last_model_decision,
        "terminal_outcome": ("retained_candidate" if result.reason_code == "repeated_query_candidate_retained"
                             else "provider_failure" if result.resource_usage.get("failed_provider_invocations", 0)
                             else "invalid_output" if result.resource_usage.get("invalid_model_outputs", 0)
                             else "budget_rejection" if "budget" in result.reason_code
                             else "model_answer" if answered
                             else "model_abstention" if result.decision == "DEFER" and last_model_decision == "DEFER"
                             else "model_escalation" if result.decision == "ESCALATE"
                             else "application_deferral"),
        "explicit_model_abstention": result.decision == "DEFER" and last_model_decision == "DEFER",
        "application_imposed_defer": result.decision == "DEFER" and last_model_decision != "DEFER",
        "abstention_appropriateness": "not_assessed",
        "support_annotation_status": support_annotation_status,
        "support_recall_initial": support_recall_initial,
        "support_recall_acquired": support_recall_acquired,
        "support_complete_initial": (None if support_recall_initial is None else support_recall_initial == 1.0),
        "newly_complete_annotated_support": (None if support_recall_initial is None else
            support_recall_initial < 1.0 and complete_annotated_support is True),
        "support_gain_follow_up": support_gain_follow_up,
        "support_recall_visible": support_recall_visible, "complete_annotated_support_acquired": complete_annotated_support,
        "alternative_sufficient_support_set_complete": complete_support_set,
        "support_precision_acquired": support_precision,
        "citation_presence": any(claim.citations_present for claim in result.claims),
        "citation_ids_valid": all(claim.citation_ids_valid for claim in result.claims) if result.claims else None,
        "citation_visibility": all(claim.citations_visible for claim in result.claims) if result.claims else None,
        "citation_reference_support_alignment": citation_support_alignment,
        "semantic_assessment": [claim.semantic_support.value for claim in result.claims],
        "follow_up_requested": model_requested_follow_up_count > 0 or executed_follow_up,
        "model_requested_follow_up": model_requested_follow_up_count > 0,
        "model_requested_follow_up_count": model_requested_follow_up_count,
        "follow_up_executed": executed_follow_up,
        "rejected_follow_up_request": rejected_follow_up_requests > 0,
        "rejected_follow_up_requests": rejected_follow_up_requests,
        "forced_follow_up_executed": any(event.event == "tool_call" and "fixed follow-up rule" in event.purpose
                                          for event in result.trace.events),
        "follow_up_outcomes": [{"outcome": event.outcome_code,
                                "new_evidence": event.newly_acquired_evidence_count}
                               for event in followup_events[1:]],
        "repeated_query_requests": repeated_query_requests,
        "empty_follow_up_retrievals": sum(
            event.success is True and event.retrieval_returned_count == 0 for event in followup_events[1:]
        ),
        "duplicate_only_follow_up_retrievals": sum(
            event.success is True and event.retrieval_returned_count is not None
            and event.retrieval_returned_count > 0 and event.newly_acquired_evidence_count == 0
            for event in followup_events[1:]
        ),
        "failed_follow_up_retrievals": sum(event.success is False for event in followup_events[1:]),
        "follow_up_new_evidence_count": sum((event.newly_acquired_evidence_count or 0)
            for event in followup_events[1:]),
        "retrieval_attempts": result.resource_usage.get("retrieval_attempts"),
        "completed_retrievals": result.resource_usage.get("completed_retrievals"),
        "failed_retrievals": result.resource_usage.get("failed_retrievals"),
        "retrieval_retries": result.resource_usage.get("retrieval_retries"),
        "retrieval_calls": result.resource_usage.get("retrieval_calls"),
        "new_evidence_count": max(0, len(acquired) - (len(followup_events[0].canonical_evidence_ids) if followup_events else 0)),
        "provider_invocations": result.resource_usage.get("provider_invocations"),
        "successful_provider_responses": result.resource_usage.get("successful_provider_responses"),
        "invalid_outputs": result.resource_usage.get("invalid_model_outputs"),
        "failed_invocations": result.resource_usage.get("failed_provider_invocations"),
        "pre_execution_rejections": result.resource_usage.get("pre_execution_rejections"),
        "known_token_subtotal": result.resource_usage.get("known_token_subtotal"),
        "input_token_subtotal": sum(input_tokens_known) if input_tokens_known else None,
        "output_token_subtotal": sum(output_tokens_known) if output_tokens_known else None,
        "token_measurement_known_calls": len(measured_model_events),
        "token_measurement_unknown_calls": len(model_events) - len(measured_model_events),
        "tokens": result.resource_usage.get("tokens"),
        "provider_reported_prompt_tokens": result.resource_usage.get("provider_reported_prompt_tokens"),
        "provider_reported_completion_tokens": result.resource_usage.get("provider_reported_completion_tokens"),
        "provider_reported_total_tokens": result.resource_usage.get("provider_reported_total_tokens"),
        "token_accounting_source": result.resource_usage.get("token_accounting_source", "historical_or_unavailable"),
        "estimated_token_subtotal": None,
        "token_measurement_complete": result.resource_usage.get("token_measurement_available"),
        "latency_seconds": result.elapsed_seconds,
        "model_latency_seconds": result.resource_usage.get("reasoning_latency_seconds"),
        "prompt_identity": dict(result.prompt_identity),
        "runtime_metadata": dict(result.runtime_metadata),
        "execution_configuration": dict(result.execution_configuration),
        "generation_configuration": dict(result.generation_configuration),
        "trace": result.trace.serialise(), "evidence": [dict(item) for item in result.evidence],
        "diagnostics": diagnostic,
    }


_SCORE_FIELDS = frozenset({
    "scoring_version", "support_metric_version", "reference_answer_applicable", "exact_match",
    "exact_match_answered", "exact_match_labeled_assignment", "exact_match_answer_yield", "token_f1",
    "required_fact_coverage", "required_facts_complete", "selective_accuracy",
    "token_f1_denominator_eligible", "required_fact_lexical_phrase_coverage",
    "required_facts_lexically_present", "answer_coverage", "selective_accuracy", "abstention",
    "terminal_outcome", "model_selected_decision", "explicit_model_abstention", "application_imposed_defer",
    "abstention_appropriateness", "support_annotation_status", "support_recall_initial",
    "support_recall_acquired", "support_gain_follow_up", "support_recall_visible",
    "complete_annotated_support_acquired", "alternative_sufficient_support_set_complete",
    "support_precision_acquired", "citation_presence", "citation_ids_valid", "citation_visibility",
    "citation_reference_support_alignment", "semantic_assessment", "follow_up_requested",
    "model_requested_follow_up", "model_requested_follow_up_count", "follow_up_executed",
    "rejected_follow_up_request", "rejected_follow_up_requests", "forced_follow_up_executed",
    "follow_up_outcomes", "repeated_query_requests", "empty_follow_up_retrievals",
    "duplicate_only_follow_up_retrievals", "failed_follow_up_retrievals", "follow_up_new_evidence_count",
    "new_evidence_count", "diagnostics",
})


def _execution_record_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in _SCORE_FIELDS and key != "legacy_scores"}


def rescore_assignment(case: EvaluationCase, row: Mapping[str, Any]) -> dict[str, Any]:
    """Reapply current scoring to a preserved JSONL assignment without calling a provider."""
    if row.get("case_id") != case.case_id or row.get("question") != case.question:
        raise ValueError(f"Execution record does not match evaluation case {case.case_id}")
    if row.get("dataset_id") != case.dataset_id or row.get("dataset_version") != case.dataset_version:
        raise ValueError(f"Execution record dataset identity does not match {case.case_id}")
    trace_data = row.get("trace")
    if not isinstance(trace_data, list) or any(not isinstance(event, dict) for event in trace_data):
        raise ValueError(f"Execution record has no structured trace: {case.case_id}")
    trace = ExecutionTrace(strategy=str(row.get("strategy", "unknown")),
                           events=[TraceEvent(**event) for event in trace_data])
    resource_usage = {
        "provider_invocations": row.get("provider_invocations"),
        "successful_provider_responses": row.get("successful_provider_responses"),
        "invalid_model_outputs": row.get("invalid_outputs"),
        "failed_provider_invocations": row.get("failed_invocations"),
        "pre_execution_rejections": row.get("pre_execution_rejections"),
        "retrieval_attempts": row.get("retrieval_attempts"),
        "completed_retrievals": row.get("completed_retrievals"),
        "failed_retrievals": row.get("failed_retrievals"),
        "retrieval_retries": row.get("retrieval_retries"),
        "retrieval_calls": row.get("retrieval_calls"),
        "known_token_subtotal": row.get("known_token_subtotal"),
        "tokens": row.get("tokens"),
        "token_measurement_available": row.get("token_measurement_complete"),
        "reasoning_latency_seconds": row.get("model_latency_seconds"),
    }
    result = InvestigationResult(
        question=case.question, strategy=str(row.get("strategy", "unknown")),
        decision=str(row.get("decision", "DEFER")), answer=row.get("answer"),
        reason_code=str(row.get("reason_code", "")), reason=str(row.get("reason", "")),
        evidence=tuple(row.get("evidence", [])), claims=(), trace=trace, resource_usage=resource_usage,
        elapsed_seconds=float(row.get("latency_seconds", 0.0)),
        prompt_identity=row.get("prompt_identity", {}), runtime_metadata=row.get("runtime_metadata", {}),
        execution_configuration=row.get("execution_configuration", {}),
        generation_configuration=row.get("generation_configuration", {}), model_reported_uncertainty=None,
    )
    scored = score_case(case, result, str(row.get("strategy", "unknown")))
    # These fields are execution-derived validation results, retained verbatim because the raw
    # claim contract is not needed to rescore answer and evidence-label metrics.
    for field_name in (
        "citation_presence", "citation_ids_valid", "citation_visibility",
        "citation_reference_support_alignment", "semantic_assessment",
    ):
        if field_name in row:
            scored[field_name] = row[field_name]
    execution_payload = _execution_record_payload(row)
    legacy_scores = {
        "scoring_version": str(row.get("scoring_version", LEGACY_SCORING_VERSION)),
        **{field_name: row.get(field_name) for field_name in _SCORE_FIELDS if field_name in row},
    }
    return {
        **execution_payload,
        **scored,
        "legacy_scores": legacy_scores,
        "source_execution_record_sha256": hashlib.sha256(
            json.dumps(execution_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def rescore_run(
    source_dir: Path,
    metadata: Mapping[str, Any],
    cases: list[EvaluationCase],
    *,
    output_dir: Path | None = None,
    scoring_version: str = SCORING_VERSION,
) -> dict[str, Any]:
    """Write a versioned scoring view of an existing run; preserve its execution ledger."""
    if scoring_version != SCORING_VERSION:
        raise ValueError(f"This code supports offline scoring version {SCORING_VERSION}")
    source_dir = source_dir.expanduser().resolve()
    ledger_path = source_dir / "assignments.jsonl"
    source_manifest_path = source_dir / "experiment.json"
    if not ledger_path.is_file() or not source_manifest_path.is_file():
        raise FileNotFoundError("Source run must contain assignments.jsonl and experiment.json")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_dataset = source_manifest.get("dataset", {})
    if source_dataset.get("dataset_id") != metadata.get("dataset_id"):
        raise ValueError("Rescore dataset identity does not match the source run")
    if source_dataset.get("version") != metadata.get("version"):
        raise ValueError("Rescore dataset version does not match the source run")
    for hash_key in ("dataset_file_sha256", "source_sha256"):
        if source_dataset.get(hash_key) is not None and source_dataset.get(hash_key) != metadata.get(hash_key):
            raise ValueError(f"Rescore dataset content hash differs: {hash_key}")
    validate_cases(cases)
    cases_by_id = {case.case_id: case for case in cases}
    input_bytes = ledger_path.read_bytes()
    source_ledger_sha256 = hashlib.sha256(input_bytes).hexdigest()
    rows = [json.loads(line) for line in input_bytes.decode("utf-8").splitlines() if line.strip()]
    assignments = {(row.get("case_id"), row.get("strategy")) for row in rows}
    expected_case_ids = set(cases_by_id)
    if {case_id for case_id, _ in assignments} != expected_case_ids:
        raise ValueError("Source ledger case IDs do not match the selected dataset cases")
    expected_strategies = {item.get("name") for item in source_manifest.get("strategies", [])}
    if {strategy for _, strategy in assignments} != expected_strategies:
        raise ValueError("Source ledger strategy identities do not match its experiment manifest")
    if len(rows) != len(assignments):
        raise ValueError("Source ledger contains duplicate case/strategy assignments")
    rescored_rows = [rescore_assignment(cases_by_id[str(row["case_id"])], row) for row in rows]
    chosen_output = output_dir or (source_dir / "rescored" / scoring_version)
    chosen_output = chosen_output.expanduser().resolve()
    if chosen_output.exists():
        raise FileExistsError(f"Rescore output already exists; choose a new versioned path: {chosen_output}")
    chosen_output.mkdir(parents=True)
    score_manifest = {
        "scoring_version": scoring_version,
        "support_metric_version": SUPPORT_METRIC_VERSION,
        "offline_only": True,
        "model_inference_performed": False,
        "source_run_directory": str(source_dir),
        "source_ledger_sha256": source_ledger_sha256,
        "source_experiment_manifest_sha256": hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
        "dataset_identity": dict(metadata),
        "case_content_sha256": {
            case.case_id: hashlib.sha256(json.dumps(asdict(case), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            for case in cases
        },
        "source_execution_record_hashes": {
            f"{row['case_id']}|{row['strategy']}": row["source_execution_record_sha256"] for row in rescored_rows
        },
        "previous_scores_preserved_in": "assignments.jsonl:legacy_scores",
    }
    ledger_output = chosen_output / "assignments.jsonl"
    ledger_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rescored_rows), encoding="utf-8")
    (chosen_output / "rescore_manifest.json").write_text(json.dumps(score_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = aggregate_results(rescored_rows)
    summary.update(scoring_version=scoring_version, source_ledger_sha256=source_ledger_sha256,
                   assignments=len(rescored_rows), offline_only=True, model_inference_performed=False)
    (chosen_output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if hashlib.sha256(ledger_path.read_bytes()).hexdigest() != source_ledger_sha256:
        raise RuntimeError("Source execution ledger changed during offline rescoring")
    return {"output_dir": chosen_output, "summary": summary, "manifest": score_manifest}


def _case_content_hashes(cases: list[EvaluationCase]) -> dict[str, str]:
    return {
        case.case_id: hashlib.sha256(
            json.dumps(asdict(case), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for case in cases
    }


def _material_prompt_identities(strategies: tuple[StrategyConfig, ...]) -> dict[str, dict[str, str]]:
    from .reasoning import (
        INVESTIGATOR_FIXED_PROMPT_VERSION,
        INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
        reasoning_provider_schema,
        reasoning_system_prompt,
    )

    result: dict[str, dict[str, str]] = {}
    for strategy in strategies:
        version = (INVESTIGATOR_FIXED_PROMPT_VERSION if strategy.strategy == "fixed"
                   else INVESTIGATOR_ITERATIVE_PROMPT_VERSION)
        prompt = reasoning_system_prompt(version, 1)
        schema = reasoning_provider_schema(version)
        result[strategy.name] = {
            "version": version,
            "content_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "schema_sha256": hashlib.sha256(schema.encode("utf-8")).hexdigest(),
        }
    return result


def _assignment_config_hash(
    metadata: Mapping[str, Any], cases: list[EvaluationCase], strategies: tuple[StrategyConfig, ...],
    model: str, endpoint: str, budgets: Mapping[str, Any], prompt_identities: Mapping[str, Any],
    generation_configuration: Mapping[str, Any],
) -> str:
    serialized = json.dumps({
        "dataset": metadata,
        "cases": _case_content_hashes(cases),
        "strategies": [asdict(item) for item in strategies],
        "model": model,
        "endpoint": endpoint,
        "budgets": dict(budgets),
        "prompt_identities": prompt_identities,
        "generation_configuration": dict(generation_configuration),
        "strategy_code_version": FORCED_QUERY_RULE_VERSION,
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _read_assignment_ledger(path: Path) -> tuple[list[dict[str, Any]], Path | None]:
    if not path.exists():
        return [], None
    raw = path.read_bytes()
    chunks = raw.splitlines(keepends=True)
    if raw and not raw.endswith((b"\n", b"\r")) and chunks:
        try:
            json.loads(chunks[-1].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            quarantined = path.with_name(f"{path.name}.truncated-{time.time_ns()}.corrupt")
            quarantined.write_bytes(chunks[-1])
            prefix = b"".join(chunks[:-1])
            path.write_bytes(prefix)
            chunks = chunks[:-1]
            recovered: Path | None = quarantined
        else:
            with path.open("ab") as stream:
                stream.write(b"\n")
            recovered = None
    else:
        recovered = None
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(chunks, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSONL record at line {index}; only a truncated final record can be quarantined") from exc
        if not isinstance(value, dict):
            raise ValueError(f"JSONL record at line {index} is not an object")
        rows.append(value)
    return rows, recovered


def run_evaluation(
    metadata: Mapping[str, Any], cases: list[EvaluationCase], *, output_dir: Path,
    model: str = "qwen3:4b", endpoint: str = "http://127.0.0.1:11434/api/chat",
    strategies: tuple[StrategyConfig, ...] = STRATEGIES, max_tokens: int = 12_000,
    max_seconds: float = 180, max_operations: int = 20,
    progress: Callable[[str], None] | None = print, resume: bool = False,
    provider_factory: Callable[[EvaluationCase, StrategyConfig], LLMProvider] | None = None,
) -> dict[str, Any]:
    validate_cases(cases)
    if not isinstance(model, str) or not model.strip() or not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("Model and provider endpoint must be non-empty strings")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
        raise ValueError("max_tokens must be a non-negative integer")
    if (isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds) or max_seconds < 0):
        raise ValueError("max_seconds must be a finite non-negative number")
    if isinstance(max_operations, bool) or not isinstance(max_operations, int) or max_operations < 0:
        raise ValueError("max_operations must be a non-negative integer")
    if not strategies or len({item.name for item in strategies}) != len(strategies):
        raise ValueError("Strategies must have unique, non-empty names")
    for strategy in strategies:
        if (not strategy.name or strategy.strategy not in {"fixed", "iterative"}
                or not 1 <= strategy.initial_k <= 64 or not 0 <= strategy.max_follow_ups <= 8
                or not 1 <= strategy.follow_up_k <= 64
                or (strategy.force_follow_up_once and strategy.strategy != "iterative")):
            raise ValueError(f"Invalid strategy configuration: {strategy}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "assignments.jsonl"
    budgets = {"max_tokens": max_tokens, "max_seconds": max_seconds, "max_operations": max_operations}
    prompt_identities = _material_prompt_identities(strategies)
    generation_configuration = {
        "temperature": 0.0, "seed": None, "num_ctx": 8192, "num_predict": 384,
        "timeout_seconds": 120, "keep_alive": "0", "stream": False, "think": False,
    }
    config_hash = _assignment_config_hash(
        metadata, cases, strategies, model, endpoint, budgets, prompt_identities, generation_configuration,
    )
    manifest_path = output_dir / "experiment.json"
    manifest = {"execution_compatibility_hash": config_hash, "scoring_version": SCORING_VERSION,
                "dataset": dict(metadata), "case_content_hashes": _case_content_hashes(cases),
                "prompt_identities": prompt_identities, "generation_configuration": generation_configuration,
                "strategy_code_version": FORCED_QUERY_RULE_VERSION, "model": model,
                "endpoint": endpoint,
                "budgets": budgets, "strategies": [asdict(item) for item in strategies],
                "expected_assignments": len(cases) * len(strategies),
                "execution_order": "dataset case order, then strategy configuration order; each assignment is written once",
                "format_version": 2}
    previous: dict[tuple[str, str], dict[str, Any]] = {}
    quarantined_tail: Path | None = None
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise ValueError("Output directory exists with another experiment; use a new path or matching --resume")
        if existing_manifest.get("format_version") != 2:
            raise ValueError("Cannot resume a pre-v2 experiment manifest; preserve it and choose a new output directory")
        if existing_manifest.get("execution_compatibility_hash") != config_hash:
            raise ValueError("Execution, prompt, dataset, labels, or strategy configuration differs from the source run")
        if existing_manifest.get("scoring_version") != SCORING_VERSION:
            raise ValueError("Scoring version differs; use the offline rescore command with a new output directory")
        if result_path.exists():
            ledger_rows, quarantined_tail = _read_assignment_ledger(result_path)
            for row in ledger_rows:
                if "case_id" not in row or "strategy" not in row or "assignment_status" not in row:
                    raise ValueError("Complete assignment record is missing its identity or outcome")
                key = (row["case_id"], row["strategy"])
                if key in previous:
                    raise ValueError(f"Duplicate completed assignment in run ledger: {key}")
                if key[0] not in {case.case_id for case in cases} or key[1] not in {strategy.name for strategy in strategies}:
                    raise ValueError(f"Unknown assignment in run ledger: {key}")
                previous[key] = row
    elif resume and result_path.exists():
        raise ValueError("Cannot resume results without their experiment manifest")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_corpus_dir = output_dir / "corpora"
    temp_corpus_dir.mkdir(exist_ok=True)
    completed: list[dict[str, Any]] = list(previous.values())
    for case in cases:
        corpus_path = temp_corpus_dir / f"{hashlib.sha256(case.case_id.encode()).hexdigest()[:16]}.json"
        if not corpus_path.exists():
            corpus_path.write_text(json.dumps(list(case.documents), ensure_ascii=False) + "\n", encoding="utf-8")
        for strategy in strategies:
            key = (case.case_id, strategy.name)
            if key in previous:
                continue
            started = time.perf_counter()
            try:
                provider = provider_factory(case, strategy) if provider_factory is not None else None
                investigator = Investigator(corpus_path, model=model, endpoint=endpoint,
                                            provider=provider, follow_up_retrieval_size=strategy.follow_up_k)
                result = investigator.investigate(
                    case.question, strategy=strategy.strategy,
                    fixed_retrieval_size=strategy.initial_k,
                    initial_retrieval_size=strategy.initial_k,
                    max_follow_up_retrievals=(strategy.max_follow_ups if strategy.strategy == "iterative" else 0),
                    max_reasoning_calls=min(8, strategy.max_follow_ups + 2 if strategy.strategy == "iterative" else 1),
                    force_follow_up_once=strategy.force_follow_up_once,
                    budget=ResourceBudget(max_tool_calls=max_operations, max_tokens=max_tokens,
                                          max_seconds=max_seconds),
                )
                row = score_case(case, result, strategy.name)
            except Exception as exc:  # preserve a failed assignment in the permanent run ledger
                row = {"assignment_status": "failed", "case_id": case.case_id, "dataset_id": case.dataset_id,
                       "dataset_version": case.dataset_version, "category": case.category,
                       "strategy": strategy.name, "failure_type": type(exc).__name__,
                       "failure_message": str(exc)[:500], "latency_seconds": time.perf_counter() - started,
                       "diagnostics": ["runner_or_provider_execution_failure"]}
            completed.append(row)
            with result_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            if progress:
                progress(f"{len(completed)}/{len(cases) * len(strategies)} {case.case_id} {strategy.name}: {row['assignment_status']}")
    summary = aggregate_results(completed)
    summary["experiment"] = manifest
    summary["completed_assignments"] = len(completed)
    summary["failed_assignments"] = sum(row["assignment_status"] != "completed" for row in completed)
    summary["resume_recovery"] = {
        "truncated_tail_quarantined": quarantined_tail is not None,
        "quarantined_file": str(quarantined_tail) if quarantined_tail is not None else None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p90": None}
    ordered = sorted(values)
    return {"mean": statistics.fmean(ordered), "median": statistics.median(ordered),
            "p90": ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)]}


def _rate_for_rows(rows: list[dict[str, Any]], key: str,
                   predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    measured = [row for row in rows if row.get(key) is not None]
    numerator = sum(predicate(row) for row in measured)
    return {"numerator": numerator, "denominator": len(measured),
            "rate": numerator / len(measured) if measured else None}


def paired_bootstrap(left: list[float], right: list[float], *, seed: int = 20261225, resamples: int = 5000) -> dict[str, Any]:
    if len(left) != len(right):
        raise ValueError("Paired samples must have equal lengths")
    if not left:
        return {"n": 0, "difference_mean": None, "ci95": None, "seed": seed}
    differences = [a - b for a, b in zip(left, right, strict=True)]
    generator = random.Random(seed)
    means = sorted(statistics.fmean(generator.choices(differences, k=len(differences))) for _ in range(resamples))
    lo = means[int(0.025 * (resamples - 1))]
    hi = means[int(0.975 * (resamples - 1))]
    return {"n": len(differences), "difference_mean": statistics.fmean(differences),
            "ci95": [lo, hi], "seed": seed, "resamples": resamples}


def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed_rows = [row for row in rows if row.get("assignment_status") == "completed"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["strategy"]), []).append(row)
    strategies: dict[str, Any] = {}
    for name, group in grouped.items():
        done = [row for row in group if row["assignment_status"] == "completed"]
        def rate(key: str, predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
            den = sum(row.get(key) is not None for row in done)
            num = sum(predicate(row) for row in done if row.get(key) is not None)
            return {"numerator": num, "denominator": den, "rate": num / den if den else None}
        strategies[name] = {
            "assigned": len(group), "completed": len(done), "failed": len(group) - len(done),
            "exact_match_answered": rate("exact_match_answered", lambda row: row.get("exact_match_answered") is True),
            "exact_match_labeled_assignments": rate("exact_match_labeled_assignment", lambda row: row.get("exact_match_labeled_assignment") is True),
            "exact_match_answer_yield": {
                "numerator": sum(row.get("exact_match_answer_yield") is True for row in done),
                "denominator": len(group),
                "rate": sum(row.get("exact_match_answer_yield") is True for row in done) / len(group) if group else None,
            },
            "answer_coverage": {
                "numerator": sum(row.get("answer_coverage") is True for row in done),
                "denominator": len(group),
                "rate": sum(row.get("answer_coverage") is True for row in done) / len(group) if group else None,
            },
            "mean_token_f1": _mean_or_none([float(row["token_f1"]) for row in done if row.get("token_f1") is not None]),
            "token_f1_denominator": sum(row.get("token_f1") is not None for row in done),
            "mean_required_fact_lexical_phrase_coverage": _mean_or_none([
                float(row["required_fact_lexical_phrase_coverage"]) for row in done
                if row.get("required_fact_lexical_phrase_coverage") is not None
            ]),
            "mean_support_recall_acquired": _mean_or_none([float(row["support_recall_acquired"]) for row in done if row.get("support_recall_acquired") is not None]),
            "mean_support_recall_initial": _mean_or_none([float(row["support_recall_initial"]) for row in done if row.get("support_recall_initial") is not None]),
            "mean_support_gain_follow_up": _mean_or_none([float(row["support_gain_follow_up"]) for row in done if row.get("support_gain_follow_up") is not None]),
            "mean_support_recall_visible": _mean_or_none([float(row["support_recall_visible"]) for row in done if row.get("support_recall_visible") is not None]),
            "complete_support": rate("complete_annotated_support_acquired", lambda row: row.get("complete_annotated_support_acquired") is True),
            "follow_up_request_rate": rate("follow_up_requested", lambda row: row.get("follow_up_requested") is True),
            "model_follow_up_request_rate": rate("model_requested_follow_up", lambda row: row.get("model_requested_follow_up") is True),
            "follow_up_execution_rate": rate("follow_up_executed", lambda row: row.get("follow_up_executed") is True),
            "rejected_follow_up_requests": sum(bool(row.get("rejected_follow_up_request")) for row in done),
            "model_selected_decisions": {
                decision: sum(row.get("model_selected_decision") == decision for row in done)
                for decision in ("ACT", "DEFER", "ACQUIRE_INFORMATION", "ESCALATE")
            },
            "explicit_model_abstentions": sum(bool(row.get("explicit_model_abstention")) for row in done),
            "application_imposed_deferrals": sum(bool(row.get("application_imposed_defer")) for row in done),
            "invalid_outputs": sum(int(row.get("invalid_outputs") or 0) for row in done),
            "provider_failures": sum(int(row.get("failed_invocations") or 0) for row in done),
            "budget_rejections": sum(row.get("terminal_outcome") == "budget_rejection" for row in done),
            "support_annotation_status_counts": {
                status: sum(row.get("support_annotation_status") == status for row in done)
                for status in sorted({str(row.get("support_annotation_status")) for row in done
                                      if row.get("support_annotation_status") is not None})
            },
            "forced_follow_up_executions": sum(bool(row.get("forced_follow_up_executed")) for row in done),
            "repeated_query_requests": sum(int(row.get("repeated_query_requests", 0)) for row in done),
            "empty_follow_up_retrievals": sum(int(row.get("empty_follow_up_retrievals", 0)) for row in done),
            "duplicate_only_follow_up_retrievals": sum(int(row.get("duplicate_only_follow_up_retrievals", 0)) for row in done),
            "failed_follow_up_retrievals": sum(int(row.get("failed_follow_up_retrievals", 0)) for row in done),
            "follow_up_new_evidence_count": sum(int(row.get("follow_up_new_evidence_count", 0)) for row in done),
            "model_invocations": _quantiles([float(row["provider_invocations"]) for row in done if row.get("provider_invocations") is not None]),
            "retrieval_attempts": _quantiles([float(row["retrieval_attempts"]) for row in done if row.get("retrieval_attempts") is not None]),
            "completed_retrievals": _quantiles([float(row["completed_retrievals"]) for row in done if row.get("completed_retrievals") is not None]),
            "failed_retrievals": _quantiles([float(row["failed_retrievals"]) for row in done if row.get("failed_retrievals") is not None]),
            "retrieval_retries": _quantiles([float(row["retrieval_retries"]) for row in done if row.get("retrieval_retries") is not None]),
            "input_token_subtotal": _quantiles([float(row["input_token_subtotal"]) for row in done if row.get("input_token_subtotal") is not None]),
            "output_token_subtotal": _quantiles([float(row["output_token_subtotal"]) for row in done if row.get("output_token_subtotal") is not None]),
            "known_token_subtotal": _quantiles([float(row["known_token_subtotal"]) for row in done if row.get("known_token_subtotal") is not None]),
            "token_measurement_coverage": rate("token_measurement_complete", lambda row: row.get("token_measurement_complete") is True),
            "investigation_latency_seconds": _quantiles([float(row["latency_seconds"]) for row in done if row.get("latency_seconds") is not None]),
            "model_latency_seconds": _quantiles([float(row["model_latency_seconds"]) for row in done if row.get("model_latency_seconds") is not None]),
            "diagnostic_counts": {label: sum(label in row.get("diagnostics", []) for row in done)
                                  for label in sorted({label for row in done for label in row.get("diagnostics", [])})},
            "follow_up_outcome_counts": {
                outcome: sum(1 for row in done for event in row.get("follow_up_outcomes", [])
                             if event.get("outcome") == outcome)
                for outcome in sorted({event.get("outcome") for row in done
                                       for event in row.get("follow_up_outcomes", []) if event.get("outcome")})
            },
        }
    comparisons: dict[str, Any] = {}
    if len(grouped) > 1:
        first = next(iter(grouped))
        for other in list(grouped)[1:]:
            left = {row["case_id"]: row for row in grouped[first] if row["assignment_status"] == "completed"}
            right = {row["case_id"]: row for row in grouped[other] if row["assignment_status"] == "completed"}
            common = sorted(set(left) & set(right))
            comparisons[f"{first}_minus_{other}"] = {"paired_cases": len(common),
                "exact_match_answered": _paired_metric(left, right, common, "exact_match_answered"),
                "exact_match_labeled_assignments": _paired_metric(left, right, common, "exact_match_labeled_assignment"),
                "exact_match_answer_yield": _paired_all_assigned(left, right, common, "exact_match_answer_yield"),
                "token_f1": _paired_metric(left, right, common, "token_f1"),
                "initial_support_recall": _paired_metric(left, right, common, "support_recall_initial"),
                "support_recall_acquired": _paired_metric(left, right, common, "support_recall_acquired"),
                "support_gain_follow_up": _paired_metric(left, right, common, "support_gain_follow_up"),
                "answer_coverage": _paired_all_assigned(left, right, common, "answer_coverage"),
                "invalid_outputs": _paired_metric(left, right, common, "invalid_outputs"),
                "provider_invocations": _paired_metric(left, right, common, "provider_invocations"),
                "retrieval_attempts": _paired_metric(left, right, common, "retrieval_attempts"),
                "known_token_subtotal": _paired_metric(left, right, common, "known_token_subtotal"),
                "latency_seconds": _paired_metric(left, right, common, "latency_seconds"),
            }
    forced_name = ("forced_follow_up_v2" if "forced_follow_up_v2" in grouped
                   else "forced_follow_up" if "forced_follow_up" in grouped else None)
    if forced_name is not None and {"model_directed_iterative", forced_name} <= set(grouped):
        left = {row["case_id"]: row for row in grouped.get("model_directed_iterative", [])}
        right = {row["case_id"]: row for row in grouped.get(forced_name, [])}
        common = sorted(set(left) & set(right))
        comparisons["model_directed_iterative_minus_forced_follow_up_v2"] = {
            "forced_strategy_identity": forced_name,
            "paired_cases": len(common),
            "initial_support_recall": _paired_metric(left, right, common, "support_recall_initial"),
            "final_support_recall": _paired_metric(left, right, common, "support_recall_acquired"),
            "incremental_support_gain": _paired_metric(left, right, common, "support_gain_follow_up"),
            "all_assignment_exact_match_yield": _paired_all_assigned(left, right, common, "exact_match_answer_yield"),
            "answered_case_exact_match": _paired_metric(left, right, common, "exact_match_answered"),
            "answer_coverage": _paired_all_assigned(left, right, common, "answer_coverage"),
            "model_calls": _paired_metric(left, right, common, "provider_invocations"),
            "retrieval_attempts": _paired_metric(left, right, common, "retrieval_attempts"),
            "known_token_subtotal": _paired_metric(left, right, common, "known_token_subtotal"),
            "latency_seconds": _paired_metric(left, right, common, "latency_seconds"),
            "interpretation": "paired cases; forced follow-up has a different retrieval and reasoning schedule; a [0, 0] interval reflects identical observed paired outcomes, not population equivalence",
        }
    stratified: dict[str, Any] = {}
    for dimension, category_fn in (
        ("dataset", lambda row: row.get("dataset_id", "unknown")),
        ("case_category", lambda row: row.get("category", "unknown")),
        ("answerability", lambda row: "known_answerable" if row.get("answerable_from_complete_corpus") is True
         else "known_unanswerable" if row.get("answerable_from_complete_corpus") is False else "unlabelled"),
        ("initial_support_coverage", lambda row: "complete" if row.get("support_recall_initial") == 1
         else "incomplete" if row.get("support_recall_initial") is not None else "unannotated"),
    ):
        dimension_rows: dict[str, dict[str, Any]] = {}
        for label in sorted({str(category_fn(row)) for row in rows}):
            subset = [row for row in rows if str(category_fn(row)) == label]
            by_strategy: dict[str, Any] = {}
            for strategy_name in sorted({str(row["strategy"]) for row in subset}):
                assigned = [row for row in subset if row["strategy"] == strategy_name]
                scored = [row for row in assigned if row["assignment_status"] == "completed"]
                by_strategy[strategy_name] = {
                    "assigned": len(assigned),
                    "completed": len(scored),
                    "failed": len(assigned) - len(scored),
                    "exact_match_answered": _rate_for_rows(
                        scored, "exact_match_answered", lambda row: row.get("exact_match_answered") is True
                    ),
                    "exact_match_labeled_assignments": _rate_for_rows(
                        scored, "exact_match_labeled_assignment", lambda row: row.get("exact_match_labeled_assignment") is True
                    ),
                    "answer_coverage": _rate_for_rows(scored, "answer_coverage", lambda row: row.get("answer_coverage") is True),
                    "mean_support_recall_acquired": _mean_or_none([
                        float(row["support_recall_acquired"]) for row in scored
                        if row.get("support_recall_acquired") is not None
                    ]),
                }
            dimension_rows[label] = {"assigned": len(subset), "by_strategy": by_strategy}
        stratified[dimension] = dimension_rows
    overall = {
        "assigned": len(rows), "completed": len(completed_rows), "failed": len(rows) - len(completed_rows),
        "exact_match_answered": _rate_for_rows(completed_rows, "exact_match_answered", lambda row: row.get("exact_match_answered") is True),
        "exact_match_labeled_assignments": _rate_for_rows(
            completed_rows, "exact_match_labeled_assignment", lambda row: row.get("exact_match_labeled_assignment") is True
        ),
        "exact_match_answer_yield": {
            "numerator": sum(row.get("exact_match_answer_yield") is True for row in completed_rows),
            "denominator": len(rows),
            "rate": sum(row.get("exact_match_answer_yield") is True for row in completed_rows) / len(rows) if rows else None,
        },
        "answer_coverage": {
            "numerator": sum(row.get("answer_coverage") is True for row in completed_rows),
            "denominator": len(rows),
            "rate": sum(row.get("answer_coverage") is True for row in completed_rows) / len(rows) if rows else None,
        },
        "mean_token_f1": _mean_or_none([float(row["token_f1"]) for row in completed_rows if row.get("token_f1") is not None]),
        "token_f1_denominator": sum(row.get("token_f1") is not None for row in completed_rows),
        "mean_support_recall_acquired": _mean_or_none([
            float(row["support_recall_acquired"]) for row in completed_rows
            if row.get("support_recall_acquired") is not None
        ]),
        "model_invocations": _quantiles([float(row["provider_invocations"]) for row in completed_rows
                                          if row.get("provider_invocations") is not None]),
        "retrieval_attempts": _quantiles([float(row["retrieval_attempts"]) for row in completed_rows
                                          if row.get("retrieval_attempts") is not None]),
        "known_token_subtotal": _quantiles([float(row["known_token_subtotal"]) for row in completed_rows
                                            if row.get("known_token_subtotal") is not None]),
        "investigation_latency_seconds": _quantiles([float(row["latency_seconds"]) for row in completed_rows
                                                     if row.get("latency_seconds") is not None]),
    }
    return {"overall": overall, "by_strategy": strategies, "paired_comparisons": comparisons,
            "stratified": stratified,
            "assignment_status_counts": {status: sum(row["assignment_status"] == status for row in rows)
                                         for status in sorted({row["assignment_status"] for row in rows})}}


def _paired_metric(left: Mapping[str, dict[str, Any]], right: Mapping[str, dict[str, Any]],
                   keys: list[str], metric: str) -> dict[str, Any]:
    pairs = [(left[key].get(metric), right[key].get(metric)) for key in keys]
    valid = [(float(a), float(b)) for a, b in pairs if a is not None and b is not None]
    return paired_bootstrap([a for a, _ in valid], [b for _, b in valid])


def _paired_all_assigned(left: Mapping[str, dict[str, Any]], right: Mapping[str, dict[str, Any]],
                         keys: list[str], metric: str) -> dict[str, Any]:
    return paired_bootstrap(
        [1.0 if left[key].get(metric) is True else 0.0 for key in keys],
        [1.0 if right[key].get(metric) is True else 0.0 for key in keys],
    )


def load_hotpot_cases(
    path: Path, *, count: int = 24, selection_version: str = "UA-002-HOTPOT-24-v1",
    exclude_source_ids: Iterable[str] = (),
) -> tuple[dict[str, Any], list[EvaluationCase]]:
    """Load the official distractor validation parquet using a deterministic hash-stratified sample."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - user-facing optional dataset adapter
        raise RuntimeError("HotpotQA loading requires the baseline dependency group (pyarrow)") from exc
    if count < 1 or count % 2:
        raise ValueError("HotpotQA sample count must be a positive even number")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if source_hash != "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6":
        raise ValueError("HotpotQA file hash does not match the recorded pinned validation artifact")
    table = parquet.read_table(path)
    required = {"id", "question", "answer", "type", "level", "context", "supporting_facts"}
    if not required <= set(table.column_names):
        raise ValueError("HotpotQA parquet is missing required official columns")
    rows = table.to_pylist()
    if len(rows) != 7405:
        raise ValueError(f"Expected 7,405 official validation rows, got {len(rows)}")
    chosen: list[dict[str, Any]] = []
    excluded = set(exclude_source_ids)
    by_type = ["bridge", "comparison"]
    per_type = count // 2
    selection: dict[str, list[str]] = {}
    for kind in by_type:
        eligible = [row for row in rows if row["type"] == kind and row["id"] not in excluded]
        eligible.sort(key=lambda row: (hashlib.sha256(f"{selection_version}|{row['id']}".encode()).hexdigest(), row["id"]))
        subset = eligible[:per_type]
        selection[kind] = [row["id"] for row in subset]
        chosen.extend(subset)
    cases: list[EvaluationCase] = []
    for index, row in enumerate(chosen, 1):
        context = row["context"]
        docs: list[dict[str, str]] = []
        for title, sentences in zip(context["title"], context["sentences"], strict=True):
            for sentence_index, text in enumerate(sentences):
                docs.append({"id": f"{title}::sentence:{sentence_index}", "text": format_source_sentence(title, text)})
        supporting = row["supporting_facts"]
        support_ids = tuple(f"{title}::sentence:{int(sent_id)}" for title, sent_id in
                            zip(supporting["title"], supporting["sent_id"], strict=True))
        case_id = f"hotpot-{index:02d}"
        cases.append(EvaluationCase(
            case_id=case_id, dataset_id="hotpotqa-distractor-validation",
            dataset_version=f"1908d6afbbead072334abe2965f91bd2709910ab:{path.name}:{selection_version}",
            question=row["question"], corpus_ref=case_id, documents=tuple(docs),
            reference_answers=(str(row["answer"]),), answerable_from_complete_corpus=True,
            required_facts=None, supporting_evidence_sets=None, annotated_supporting_evidence=support_ids,
            category=f"{row['type']}/{row['level']}",
            expected_evidence_available=True,
            annotation_limitations=("Supporting facts are an incomplete annotation, not proof of semantic sufficiency.",
                                    "Retrieval is restricted to supplied distractor contexts, not open-domain search."),
        ))
    validate_cases(cases)
    metadata = {"dataset_id": "hotpotqa-distractor-validation", "version": "official distractor validation; revision 1908d6afbbead072334abe2965f91bd2709910ab",
                "source_split": "official distractor validation (development) split", "source_sha256": source_hash,
                "license": "CC BY-SA 4.0", "selection_version": selection_version,
                "selection_rule": f"first {per_type} eligible bridge and {per_type} eligible comparison rows sorted by SHA256({selection_version}|source_id)",
                "selection_source_ids": selection, "context_setting": "retrieval within the supplied distractor paragraphs",
                "excluded_source_ids": sorted(excluded),
                "case_id_to_source_id": {case.case_id: source_id for case, source_id in zip(
                    cases, selection["bridge"] + selection["comparison"], strict=True
                )},
                "prior_development_overlap": None}
    return metadata, cases
