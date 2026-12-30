"""Opt-in entity-conditioned retrieval through the shared Investigator controller."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

from .answer_generation import (
    UA006A_DIRECT_ANSWER_PROMPT_VERSION,
    estimate_evidence_answer_prompt_tokens,
)
from .contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    PlannedAction,
    ResourceBudget,
    ToolFailure,
    ToolResult,
)
from .controller import ExecutionController, TraceEvent
from .entity_conditioned import (
    EntitySelectionResult,
    canonical_passage_id,
    runtime_evidence_id,
    select_entity_conditioned_query,
    source_document_identity,
)
from .evidence_context import build_evidence_context
from .investigator import InvestigationResult, Investigator
from .providers import OllamaProvider
from .retrieval_bm25 import BM25EvidenceTool, BM25Retriever
from .tools import ToolRegistry
from .validation import SemanticSupport, ValidatedClaim


class UniqueBM25EvidenceTool:
    """Canonical-identity adapter over the existing shared BM25 evidence tool."""

    def __init__(self, retriever: BM25Retriever, records_by_key: Mapping[str, Mapping[str, Any]],
                 case_id: str, max_top_k: int, max_context_records: int,
                 max_context_bytes: int) -> None:
        self.records_by_key = records_by_key
        self.base_tool = BM25EvidenceTool(retriever, case_id=case_id, max_top_k=max_top_k,
            max_context_records=max_context_records, max_context_bytes=max_context_bytes)
        self.contract = self.base_tool.contract

    def invoke(self, arguments: dict[str, object], context: ExecutionContext) -> ToolResult:
        request = dict(arguments)
        canonical_exclusions = request.get("exclude_canonical_ids", ())
        if isinstance(canonical_exclusions, (tuple, list)):
            key_by_canonical: dict[str, str] = {}
            version = self.base_tool.retriever.dataset_version
            for key, record in self.records_by_key.items():
                reference = EvidenceReference("configured_corpus", str(key), "document", version, 0)
                key_by_canonical[canonical_passage_id(reference, record)] = str(key)
            request["exclude_canonical_ids"] = tuple(
                key_by_canonical.get(str(identity), str(identity)) for identity in canonical_exclusions
            )
        result = self.base_tool.invoke(request, context)
        if result.failure is not None:
            return result
        payload = dict(result.payload)
        retrieved_references = payload.get("retrieved_references", ())
        retained_references = payload.get("acquired_references", ())
        if (not isinstance(retrieved_references, tuple) or not isinstance(retained_references, tuple)
                or not all(isinstance(reference, EvidenceReference)
                           for reference in retrieved_references + retained_references)):
            return ToolResult(self.contract.name, {"query": arguments.get("query")},
                failure=ToolFailure("invalid_evidence_pair", "Shared BM25 tool returned mismatched evidence."))
        try:
            retrieved_records = tuple(self.records_by_key[str(reference.record_key)]
                                      for reference in retrieved_references)
            retained_records = tuple(self.records_by_key[str(reference.record_key)]
                                     for reference in retained_references)
            retrieved_canonical = tuple(canonical_passage_id(reference, record)
                                        for reference, record in zip(retrieved_references, retrieved_records, strict=True))
            retained_canonical = tuple(canonical_passage_id(reference, record)
                                       for reference, record in zip(retained_references, retained_records, strict=True))
            document_ids = tuple(source_document_identity(reference, record)
                                 for reference, record in zip(retrieved_references, retrieved_records, strict=True))
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(self.contract.name, {"query": arguments.get("query")},
                failure=ToolFailure("invalid_canonical_identity", str(exc)))
        runtime_ids = tuple(runtime_evidence_id(reference) for reference in retrieved_references)
        payload.update({"evidence_canonical_ids": retrieved_canonical,
            "retrieved_canonical_ids": retrieved_canonical,
            "acquired_canonical_ids": retrieved_canonical,
            "context_retained_canonical_ids": retained_canonical,
            "canonical_passage_ids": retained_canonical,
            "source_document_ids": document_ids, "runtime_evidence_ids": runtime_ids,
            "retrieved_references": retrieved_references, "retrieved_records": retrieved_records,
            "acquired_references": retained_references, "acquired_records": retained_records,
            "retrieved_unique_count": len(retrieved_references),
            "acquired_unique_count": len(retrieved_references),
            "context_retained_unique_count": len(retained_references),
            "newly_acquired_evidence_count": len(retrieved_references)})
        metadata = payload.get("retrieval_metadata", {})
        if isinstance(metadata, Mapping):
            payload.update({"outcome_code": metadata.get("outcome_code"),
                "total_matches": metadata.get("total_matches"),
                "returned_count": metadata.get("returned_count"),
                "excluded_by_top_k": metadata.get("excluded_by_top_k"),
                "context_excluded_count": metadata.get("context_excluded_count"),
                "context_truncated": metadata.get("context_truncated"),
                "context_bytes": metadata.get("context_bytes")})
        alias_map = payload.get("retrieval_alias_map", ())
        payload["retrieval_alias_map"] = tuple(alias_map)
        return ToolResult(result.tool_name, payload, result.evidence, result.usage_calls,
            result.usage_tokens, result.usage_cost, result.failure)


@dataclass
class EntityConditionedRetrievalStrategy:
    """One initial search, an optional policy-selected follow-up, then a terminal step."""

    tool_name: str
    case_id: str
    question: str
    corpus_records: tuple[Mapping[str, Any], ...]
    initial_size: int
    follow_up_size: int
    retrieval_policy: str = "entity_conditioned"
    name: str = "entity_conditioned"
    phase: str = "initial"
    query: str = ""
    selection: EntitySelectionResult | None = None
    fallback_reason: str | None = None
    terminal: bool = False
    retrieval_failure: str | None = None
    selection_event: TraceEvent | None = None
    selection_latency_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.query = self.question

    @property
    def request_acquisition(self) -> bool:
        return self.phase in {"initial", "follow_up"} and not self.terminal

    def next_action(self, state: AgentState) -> PlannedAction:
        if self.phase == "initial":
            self.phase = "await_initial"
            return PlannedAction("initial BM25 retrieval", self.tool_name,
                {"query": self.question, "case_id": self.case_id, "top_k": self.initial_size,
                 "exclude_canonical_ids": ()})
        if self.phase == "follow_up":
            self.phase = "await_follow_up"
            excluded = tuple(str(identity) for identity in getattr(self, "acquired_canonical_ids", ()))
            purpose = ("entity-conditioned follow-up retrieval" if self.retrieval_policy == "entity_conditioned"
                       and self.selection is not None and self.selection.selected_entity is not None
                       else "ordinary question continuation" if self.retrieval_policy == "ordinary"
                       else "ordinary continuation fallback")
            return PlannedAction(purpose, self.tool_name,
                {"query": self.query, "case_id": self.case_id, "top_k": self.follow_up_size,
                 "exclude_canonical_ids": excluded})
        self.terminal = True
        return PlannedAction("finish bounded entity-conditioned retrieval", decision=DecisionAction.DEFER,
            reason_code="reader_pending")

    def observe(self, state: AgentState, result: ToolResult) -> None:
        if self.phase == "await_initial":
            if result.failure is not None:
                self.retrieval_failure = result.failure.code
                self.fallback_reason = "initial_retrieval_failed"
                self.phase = "done"
                self.terminal = True
                return
            evidence_rows, reference_by_runtime_id = _evidence_rows_from_result(result)
            self.acquired_canonical_ids = tuple(
                str(identity) for identity in result.payload.get("retrieved_canonical_ids", ())
            )
            if self.retrieval_policy in {"ordinary", "initial_only"}:
                self.selection = None
                self.query = self.question
                self.fallback_reason = ("initial_only_policy_selected" if self.retrieval_policy == "initial_only"
                                        else "ordinary_policy_selected")
                selection_summary: dict[str, Any] = {"retrieval_policy": self.retrieval_policy, "selected_entity": None,
                    "follow_up_query": self.question, "fallback_status": False,
                    "fallback_reason": self.fallback_reason}
            else:
                selection_started = time.perf_counter()
                self.selection = select_entity_conditioned_query(self.question, evidence_rows,
                    self.corpus_records, reference_by_runtime_id)
                self.selection_latency_seconds = time.perf_counter() - selection_started
                self.query = self.selection.follow_up_query
                self.fallback_reason = self.selection.fallback_reason
                if len(self.query) > 512:
                    self.query = self.question
                    self.fallback_reason = "entity_follow_up_query_over_512_characters_question_fallback"
                selection_summary = self.selection.to_dict()
                selection_summary["retrieval_policy"] = "entity_conditioned"
                selection_summary["executed_follow_up_query"] = self.query
                selection_summary["execution_fallback_reason"] = self.fallback_reason
            selection_summary["input_evidence_identities"] = [
                {key: item[key] for key in ("evidence_id", "canonical_passage_id",
                    "source_document_identity", "source_title", "retrieval_rank")}
                for item in evidence_rows
            ]
            self.selection_event = TraceEvent(iteration=1,
                event="entity_selection" if self.retrieval_policy == "entity_conditioned" else "retrieval_policy",
                actor="entity_conditioned_selector" if self.retrieval_policy == "entity_conditioned"
                    else "investigator_retrieval_policy",
                purpose=("stop after initial evidence; no follow-up retrieval"
                         if self.retrieval_policy == "initial_only"
                         else "use explicitly selected ordinary continuation" if self.retrieval_policy == "ordinary"
                         else "select an undiscovered title from visible input"),
                success=(True if self.retrieval_policy in {"ordinary", "initial_only"}
                         else self.selection is not None and self.selection.selected_entity is not None),
                decision="follow_up" if self.follow_up_size else "stop",
                query=self.query,
                evidence_ids=tuple(item["evidence_id"] for item in evidence_rows),
                investigation_summary=selection_summary)
            has_budget_for_search_and_reader = state.budget.tool_calls + 2 <= state.budget.budget.max_tool_calls
            can_follow = (self.follow_up_size > 0 and state.budget.acquisition_available()
                          and has_budget_for_search_and_reader and state.budget.iterations < state.budget.budget.max_iterations)
            if can_follow:
                self.phase = "follow_up"
            else:
                if self.follow_up_size == 0:
                    self.fallback_reason = "follow_up_disabled"
                elif not has_budget_for_search_and_reader:
                    self.fallback_reason = "shared_operation_budget_cannot_cover_follow_up_and_reader"
                elif state.budget.iterations >= state.budget.budget.max_iterations:
                    self.fallback_reason = "iteration_budget_cannot_cover_follow_up"
                else:
                    self.fallback_reason = "acquisition_time_budget_exhausted"
                self.phase = "done"
                self.terminal = True
            state.investigation_summary = selection_summary
            return
        if self.phase == "await_follow_up":
            if result.failure is None:
                self.acquired_canonical_ids = tuple(dict.fromkeys(
                    (*getattr(self, "acquired_canonical_ids", ()),
                     *(str(identity) for identity in result.payload.get("retrieved_canonical_ids", ())))
                ))
            if result.failure is not None:
                self.retrieval_failure = result.failure.code
                self.fallback_reason = "follow_up_retrieval_failed_initial_evidence_preserved"
            elif (int(result.payload.get("retrieved_unique_count", 0) or 0) > 0
                    and int(result.payload.get("context_retained_unique_count", 0) or 0) == 0):
                self.fallback_reason = "follow_up_passages_acquired_but_excluded_from_retrieval_context"
            elif int(result.payload.get("retrieved_unique_count", 0) or 0) == 0 or not result.evidence:
                self.fallback_reason = "follow_up_returned_no_new_unique_passages_initial_evidence_preserved"
            self.phase = "done"
            self.terminal = True


def _evidence_rows_from_result(result: ToolResult) -> tuple[list[dict[str, Any]], dict[str, EvidenceReference]]:
    references = result.payload.get("retrieved_references", ())
    records = result.payload.get("retrieved_records", ())
    if not isinstance(references, tuple) or not isinstance(records, tuple) or len(references) != len(records):
        raise ValueError("retrieval tool returned mismatched canonical references and records")
    rows: list[dict[str, Any]] = []
    reference_by_runtime_id: dict[str, EvidenceReference] = {}
    for rank, (reference, record) in enumerate(zip(references, records, strict=True), 1):
        if not isinstance(reference, EvidenceReference) or not isinstance(record, Mapping):
            raise ValueError("retrieval tool returned an invalid evidence pair")
        runtime_id = runtime_evidence_id(reference)
        canonical_passage_id(reference, record)
        body = record.get("content")
        if not isinstance(body, str) or not body.strip():
            body = record.get("text")
        if not isinstance(body, str) or not body.strip():
            raise ValueError(f"canonical passage has missing or blank content: {reference.record_key}")
        rows.append({"evidence_id": runtime_id, "passage_id": str(reference.record_key),
            "canonical_passage_id": canonical_passage_id(reference, record),
            "source_document_identity": source_document_identity(reference, record),
            "content": body, "source_title": record.get("source_title", ""),
            "retrieval_rank": rank})
        reference_by_runtime_id[runtime_id] = reference
    return rows, reference_by_runtime_id


def _all_acquired_evidence(observations: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for round_number, payload in enumerate(observations, 1):
        references = payload.get("retrieved_references", ())
        records = payload.get("retrieved_records", ())
        retained_ids = set(str(identity) for identity in payload.get("context_retained_canonical_ids", ()))
        if not isinstance(references, tuple) or not isinstance(records, tuple):
            continue
        score_values = payload.get("retrieval_metadata", {}).get("bm25_scores", ())
        scores = dict(score_values) if isinstance(score_values, tuple) else {}
        for reference, record in zip(references, records, strict=True):
            if not isinstance(reference, EvidenceReference) or not isinstance(record, Mapping):
                continue
            passage_id = canonical_passage_id(reference, record)
            if passage_id in seen:
                continue
            seen.add(passage_id)
            runtime_id = runtime_evidence_id(reference)
            body = record.get("text")
            if not isinstance(body, str) or not body.strip():
                body = record.get("content")
            if not isinstance(body, str) or not body.strip():
                raise ValueError(f"canonical passage has missing or blank reader content: {passage_id}")
            output.append({
                "evidence_id": runtime_id,
                "runtime_evidence_id": runtime_id,
                "canonical_passage_id": passage_id,
                "source_document_identity": source_document_identity(reference, record),
                "source_title": record.get("source_title"),
                "reference": asdict(reference),
                "content": body,
                "record": dict(record),
                "acquired_in_round": round_number,
                "retained_in_retrieval_context": passage_id in retained_ids,
                "reader_visible_in_calls": [],
                "retrieval_score": scores.get(runtime_id),
                "score_status": "raw_query_corpus_dependent_bm25" if runtime_id in scores else "unavailable",
            })
    return output


def _reader_claims(answer_result: Any, evidence: list[dict[str, Any]]) -> tuple[ValidatedClaim, ...]:
    if not answer_result.operationally_accepted or not answer_result.answer:
        return ()
    references_by_runtime = {item["evidence_id"]: EvidenceReference(**item["reference"]) for item in evidence}
    refs = tuple(references_by_runtime[identity] for identity in answer_result.citations
                 if identity in references_by_runtime)
    return (ValidatedClaim(answer_result.answer, refs, citation_ids_valid=True, citations_visible=True,
        semantic_support=SemanticSupport.NOT_ASSESSED),)


def _direct_finish_trace_label(strategy_name: str, selection: EntitySelectionResult | None,
        follow_up_attempted: bool, fallback_reason: str | None) -> tuple[str, str]:
    if strategy_name == "initial_only":
        return "initial_only_investigator", "finish initial-only investigation"
    if strategy_name == "ordinary_continuation":
        return "ordinary_continuation_investigator", "finish ordinary continuation investigation"
    selected_entity = selection.selected_entity if selection is not None else None
    query_fallback = "question_fallback" in (fallback_reason or "")
    if not follow_up_attempted:
        if selected_entity is not None:
            return "entity_conditioned_investigator", "finish after entity selection without a follow-up call"
        return "entity_conditioned_investigator", "finish after ordinary fallback without a follow-up call"
    if selected_entity is None or query_fallback:
        return "entity_conditioned_investigator", "finish after ordinary continuation fallback"
    return "entity_conditioned_investigator", "finish entity-conditioned investigation"


def run_entity_conditioned_investigation(investigator: Investigator, question: str, *,
        initial_size: int = 8, follow_up_size: int = 3,
        budget: ResourceBudget | None = None, max_output_tokens: int = 384,
        max_model_calls: int = 1, retrieval_policy: str = "entity_conditioned",
        strategy_name: str | None = None) -> InvestigationResult:
    """Execute one shared direct-reader policy and its bounded evidence retrieval."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Investigation question must be non-empty")
    if retrieval_policy not in {"initial_only", "ordinary", "entity_conditioned"}:
        raise ValueError("retrieval_policy must be 'initial_only', 'ordinary' or 'entity_conditioned'")
    if isinstance(initial_size, bool) or not isinstance(initial_size, int) or not 1 <= initial_size <= 64:
        raise ValueError("Entity-conditioned initial retrieval size must be between 1 and 64")
    if isinstance(follow_up_size, bool) or not isinstance(follow_up_size, int) or not 0 <= follow_up_size <= 3:
        raise ValueError("Entity-conditioned follow-up size must be between 0 and 3")
    if (isinstance(max_model_calls, bool) or not isinstance(max_model_calls, int)
            or not 1 <= max_model_calls <= 16):
        raise ValueError("Entity-conditioned reader call limit must be between 1 and 16")
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or not 1 <= max_output_tokens <= 384:
        raise ValueError("Maximum output tokens must be between 1 and 384")
    selected_budget = budget or ResourceBudget(max_iterations=4, max_tool_calls=4, max_tokens=12_000,
        max_seconds=180, max_retries=0, max_cost=0)
    effective_budget = ResourceBudget(**asdict(selected_budget))
    if effective_budget.max_iterations < 0 or effective_budget.max_tool_calls < 0 or effective_budget.max_tokens < 0:
        raise ValueError("Investigation budgets must be non-negative")
    if effective_budget.max_seconds < 0:
        raise ValueError("Investigation time budget must be non-negative")
    if not math.isfinite(effective_budget.max_seconds):
        raise ValueError("Investigation time budget must be finite")
    started = time.perf_counter()
    version = f"sha256:{investigator.corpus_sha256}"
    retriever = investigator.integrated_retriever()
    records_by_key = {str(row["id"]): row for row in investigator.records}
    tool = UniqueBM25EvidenceTool(retriever, records_by_key, "investigation",
        max(1, initial_size, follow_up_size), investigator.max_context_records, investigator.max_context_bytes)
    registry = ToolRegistry()
    registry.register(tool)
    context = ExecutionContext("investigation", version, 0, (0,))
    state = AgentState(question.strip(), context, BudgetLedger(effective_budget))
    resolved_strategy_name = strategy_name or ({"initial_only": "initial_only",
        "ordinary": "ordinary_continuation", "entity_conditioned": "entity_conditioned"}[retrieval_policy])
    strategy = EntityConditionedRetrievalStrategy(tool.contract.name, "investigation", question.strip(),
        tuple(investigator.records), initial_size, follow_up_size, retrieval_policy, resolved_strategy_name)
    trace = ExecutionController(registry).run(state, strategy)
    if strategy.selection_event is not None:
        trace.events.insert(1, strategy.selection_event)

    evidence = _all_acquired_evidence(state.observations)
    visible_evidence: list[dict[str, Any]] = []
    accumulated_context = None
    if evidence:
        acquired_references = tuple(EvidenceReference(**item["reference"]) for item in evidence)
        model_records = tuple({"text": str(item["content"])} for item in evidence)
        accumulated_context = build_evidence_context(acquired_references, model_records,
            snapshot=0, dataset_version=version, tool_calls=state.budget.tool_calls,
            max_records=investigator.max_context_records, max_bytes=investigator.max_context_bytes)
        for index, (reference, record) in enumerate(zip(
                accumulated_context.aliases.aliases.values(), accumulated_context.records, strict=True), 1):
            runtime_id = runtime_evidence_id(reference)
            match = next(item for item in evidence if item["evidence_id"] == runtime_id)
            match["citation_alias"] = f"E{index}"
            match["retained_in_final_context"] = True
            visible_evidence.append({"evidence_id": runtime_id, "content": str(record["text"])})
        visible_ids = {item["evidence_id"] for item in visible_evidence}
        for item in evidence:
            if item["evidence_id"] not in visible_ids:
                item["citation_alias"] = None
                item["retained_in_final_context"] = False
    follow_up_acquired_ids = {item["evidence_id"] for item in evidence if item["acquired_in_round"] > 1}
    reader_context_ids = {item["evidence_id"] for item in visible_evidence}
    if follow_up_acquired_ids and not follow_up_acquired_ids.intersection(reader_context_ids):
        strategy.fallback_reason = "follow_up_passages_acquired_but_excluded_from_reader_context"
    answer_result = None
    budget_failure: str | None = None
    estimated_reader_prompt_tokens: int | None = None
    estimated_reader_required_tokens: int | None = None
    remaining_token_budget_before_reader = max(0, effective_budget.max_tokens - state.budget.tokens)
    reader_timeout_seconds: float | None = None
    reader_budget_check = "not_attempted"
    if evidence:
        if not visible_evidence:
            budget_failure = "reader_context_empty_after_limits"
            reader_budget_check = "reader_context_empty"
        elif max_model_calls < 1:
            budget_failure = "reader_model_call_limit_exhausted"
            reader_budget_check = "reader_call_limit_exhausted"
        elif remaining_token_budget_before_reader <= 0:
            budget_failure = "reader_token_budget_exhausted"
            reader_budget_check = "token_budget_exhausted_before_call"
        else:
            estimated_reader_prompt_tokens = estimate_evidence_answer_prompt_tokens(
                question.strip(), visible_evidence, prompt_version=UA006A_DIRECT_ANSWER_PROMPT_VERSION)
            estimated_reader_required_tokens = estimated_reader_prompt_tokens + max_output_tokens
            if estimated_reader_required_tokens > remaining_token_budget_before_reader:
                budget_failure = "reader_estimated_token_budget_exhausted"
                reader_budget_check = "estimated_prompt_plus_output_exceeds_remaining_tokens"
            elif state.budget.tool_calls + 1 > effective_budget.max_tool_calls:
                budget_failure = "reader_operation_budget_exhausted"
                reader_budget_check = "operation_budget_exhausted_before_call"
            else:
                reader_timeout_seconds = effective_budget.max_seconds - state.budget.elapsed_seconds()
                if reader_timeout_seconds <= 0:
                    budget_failure = "reader_time_budget_exhausted"
                    reader_budget_check = "time_budget_exhausted_before_call"
                elif not state.budget.reporting_available():
                    budget_failure = "reader_reporting_budget_exhausted"
                    reader_budget_check = "reporting_budget_exhausted_before_call"
                elif not state.budget.reserve_tool():
                    budget_failure = "reader_resource_budget_exhausted"
                    reader_budget_check = "shared_budget_reservation_failed"
                else:
                    reader_budget_check = "pre_call_estimate_within_budget"
                    answer_result = investigator.generate_answer(question.strip(), visible_evidence,
                        max_output_tokens=max_output_tokens,
                        prompt_version=UA006A_DIRECT_ANSWER_PROMPT_VERSION,
                        timeout_seconds=reader_timeout_seconds)
                    usage = answer_result.token_usage
                    total_tokens = usage.get("total_tokens")
                    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
                        if state.budget.tokens + total_tokens > state.budget.budget.max_tokens:
                            budget_failure = "reported_usage_exceeded_budget"
                            reader_budget_check = "provider_usage_exceeded_budget_after_call"
                        else:
                            state.budget.tokens += total_tokens

    accepted = bool(answer_result and answer_result.operationally_accepted and budget_failure is None)
    decision = "ACT" if accepted else "DEFER"
    follow_up_attempted = any(event.event == "tool_call"
        and event.purpose != "initial BM25 retrieval" for event in trace.events)
    if accepted:
        if resolved_strategy_name == "initial_only":
            reason_code = "initial_only_answer_accepted"
        elif resolved_strategy_name == "ordinary_continuation":
            reason_code = "ordinary_continuation_answer_accepted"
        elif retrieval_policy == "entity_conditioned" and not follow_up_attempted:
            reason_code = ("entity_conditioned_selection_only_answer_accepted"
                if strategy.selection is not None and strategy.selection.selected_entity is not None
                else "entity_conditioned_fallback_without_follow_up_answer_accepted")
        elif retrieval_policy == "entity_conditioned" and (
                strategy.selection is None or strategy.selection.selected_entity is None
                or "fallback" in (strategy.fallback_reason or "")):
            reason_code = "entity_conditioned_fallback_answer_accepted"
        else:
            reason_code = "entity_conditioned_answer_accepted"
    elif budget_failure is not None:
        reason_code = budget_failure
    elif answer_result is not None:
        reason_code = answer_result.validation_status
    else:
        reason_code = strategy.retrieval_failure or "no_evidence_available"
    reason = ("A structurally accepted answer with visible citations was produced; semantic correctness is not assessed."
        if accepted else reason_code)
    claims = _reader_claims(answer_result, evidence) if answer_result is not None and accepted else ()
    if answer_result is not None:
        visible_ids = {item["evidence_id"] for item in visible_evidence}
        for item in evidence:
            item["model_visible_in_calls"] = [1] if item["evidence_id"] in visible_ids else []
            item["reader_visible_in_calls"] = item["model_visible_in_calls"]
    else:
        visible_evidence = []
        for item in evidence:
            item["model_visible_in_calls"] = []
            item["reader_visible_in_calls"] = []
    if trace.events and trace.events[-1].event in {"decision", "terminal_override", "phase_budget_exhausted"}:
        final_actor, final_purpose = _direct_finish_trace_label(resolved_strategy_name,
            strategy.selection, follow_up_attempted, strategy.fallback_reason)
        trace.events[-1] = replace(trace.events[-1], decision=decision,
            actor=final_actor, purpose=final_purpose, reason_code=reason_code, explanation=reason)
    if answer_result is not None:
        usage = answer_result.token_usage
        reader_event = TraceEvent(iteration=len(trace.events), event="answer_generation",
            actor="investigator_direct_reader", purpose="one direct answer over accumulated evidence",
            success=answer_result.execution_status == "successful_provider_response",
            failure_code=None if answer_result.error is None else answer_result.validation_status,
            calls=1, evidence_count=len(visible_evidence), decision="accepted" if accepted else "rejected",
            evidence_ids=tuple(item["evidence_id"] for item in visible_evidence),
            canonical_evidence_ids=tuple(item["canonical_passage_id"] for item in evidence
                if item["evidence_id"] in {visible["evidence_id"] for visible in visible_evidence}),
            prompt_version=answer_result.prompt_version, prompt_content_sha256=answer_result.prompt_sha256,
            rendered_prompt_sha256=answer_result.request_sha256, provider_invoked=True,
            provider_response_received=answer_result.execution_status == "successful_provider_response",
            validation_outcome=answer_result.validation_status, raw_model_output=answer_result.raw_model_output,
            input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"), token_usage_known=bool(usage.get("usage_known")),
            reasoning_latency_seconds=answer_result.latency_seconds, visible_evidence_ids=tuple(
                item["evidence_id"] for item in visible_evidence))
        if trace.events and trace.events[-1].event in {"decision", "terminal_override", "phase_budget_exhausted"}:
            trace.events.insert(len(trace.events) - 1, reader_event)
        else:
            trace.events.append(reader_event)
    if not trace.events or trace.events[-1].event not in {
        "decision", "terminal_override", "phase_budget_exhausted",
    }:
        final_actor, final_purpose = _direct_finish_trace_label(resolved_strategy_name,
            strategy.selection, follow_up_attempted, strategy.fallback_reason)
        trace.events.append(TraceEvent(iteration=max(1, state.budget.iterations), event="decision",
            actor=final_actor, purpose=final_purpose,
            success=accepted, decision=decision, reason_code=reason_code, explanation=reason,
            canonical_evidence_ids=tuple(item["canonical_passage_id"] for item in visible_evidence),
            visible_evidence_ids=tuple(item["evidence_id"] for item in visible_evidence)))

    elapsed = time.perf_counter() - started
    entity_details: dict[str, Any] = strategy.selection.to_dict() if strategy.selection is not None else {
        "retrieval_policy": retrieval_policy, "selected_entity": None,
        "follow_up_query": strategy.query, "fallback_status": retrieval_policy == "entity_conditioned",
        "fallback_reason": ("initial_only_policy_selected" if retrieval_policy == "initial_only"
                            else "ordinary_policy_selected" if retrieval_policy == "ordinary"
                            else strategy.fallback_reason or "initial_retrieval_failed")}
    entity_details["execution_fallback_reason"] = strategy.fallback_reason
    entity_details["selection_latency_seconds"] = strategy.selection_latency_seconds
    provider_calls = 0 if answer_result is None else 1
    tokens = (answer_result.token_usage.get("total_tokens") if answer_result is not None else None)
    measured_retrieval_latencies = [
        float(payload["retrieval_metadata"]["search_elapsed_seconds"])
        for payload in state.observations
        if isinstance(payload.get("retrieval_metadata"), Mapping)
        and isinstance(payload["retrieval_metadata"].get("search_elapsed_seconds"), (int, float))
    ]
    retrieval_latency = sum(measured_retrieval_latencies) if measured_retrieval_latencies else None
    runtime = {"provider": type(investigator.provider).__name__, "model": investigator.model,
        "endpoint": getattr(investigator.provider, "endpoint", None),
        "corpus_sha256": investigator.corpus_sha256, "model_digest": None,
        "model_format": None, "model_quantization": None, "ollama_server_version": None,
        "metadata_status": "not_supported_by_provider", "metadata_error": None}
    if isinstance(investigator.provider, OllamaProvider):
        try:
            model_metadata = investigator.provider.verify_model_metadata()
        except Exception as exc:  # optional provenance lookup cannot erase an investigation
            runtime.update({"metadata_status": "unavailable", "metadata_error": str(exc)[:240]})
        else:
            details = model_metadata.get("details")
            details = details if isinstance(details, dict) else {}
            runtime.update({"metadata_status": "available", "model": model_metadata.get("name", investigator.model),
                "model_digest": model_metadata.get("digest"), "model_format": details.get("format"),
                "model_quantization": details.get("quantization_level"),
                "ollama_server_version": model_metadata.get("ollama_server_version")})
    generation = {name: getattr(investigator.provider, name, None)
        for name in ("temperature", "seed", "num_ctx", "num_predict", "timeout_seconds", "keep_alive")}
    provider_output_limit = getattr(investigator.provider, "num_predict", None)
    generation.update({
        "application_output_token_limit": max_output_tokens,
        "provider_output_token_limit": provider_output_limit
            if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool) else None,
        "effective_output_token_limit": min(max_output_tokens, provider_output_limit)
            if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool)
            else max_output_tokens,
        "effective_output_token_limit_status": "application_and_provider_limits"
            if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool)
            else "application_request_limit_provider_unknown",
    })
    return InvestigationResult(question.strip(), resolved_strategy_name, decision,
        answer_result.answer if accepted and answer_result is not None else None,
        reason_code, reason, claims, trace,
        {"retrieval_calls": sum(event.event == "tool_call" for event in trace.events),
         "retrieval_attempts": sum(event.event in {"tool_call", "retry_scheduled"} for event in trace.events),
         "initial_evidence_count": sum(item["acquired_in_round"] == 1 for item in evidence),
         "additional_evidence_count": sum(item["acquired_in_round"] > 1 for item in evidence),
         "evidence_count": len(evidence),
         "context_retained_evidence_count": sum(bool(item.get("retained_in_final_context")) for item in evidence),
         "reader_visible_evidence_count": len(visible_evidence) if answer_result is not None else 0,
         "context_excluded_evidence_count": (len(evidence) if accumulated_context is None else accumulated_context.omitted_records),
         "retrieval_context_excluded_evidence_count": sum(
             int(payload.get("retrieval_metadata", {}).get("context_excluded_count", 0))
             for payload in state.observations
             if isinstance(payload.get("retrieval_metadata"), Mapping)),
         "provider_invocations": provider_calls,
         "model_calls": provider_calls, "entity_discovery_model_calls": 0,
         "successful_provider_responses": int(answer_result is not None and
             answer_result.execution_status == "successful_provider_response"),
         "failed_provider_invocations": int(answer_result is not None and
             answer_result.execution_status == "provider_failure"),
         "invalid_model_outputs": int(answer_result is not None and
             answer_result.execution_status == "invalid_output"),
         "tokens": tokens, "known_token_subtotal": tokens if isinstance(tokens, int) else 0,
         "provider_reported_prompt_tokens": (None if answer_result is None else
             answer_result.token_usage.get("prompt_tokens")),
         "provider_reported_completion_tokens": (None if answer_result is None else
             answer_result.token_usage.get("completion_tokens")),
         "provider_reported_total_tokens": tokens,
         "estimated_reader_prompt_tokens": estimated_reader_prompt_tokens,
         "estimated_reader_required_tokens": estimated_reader_required_tokens,
         "remaining_token_budget_before_reader": remaining_token_budget_before_reader,
         "reader_budget_check": reader_budget_check,
         "reader_timeout_seconds": reader_timeout_seconds,
         "post_call_token_budget_exceeded": budget_failure == "reported_usage_exceeded_budget",
         "token_accounting_source": ("provider_reported" if answer_result is not None
             and answer_result.token_usage.get("usage_known") else "unavailable"),
         "retrieval_latency_seconds": retrieval_latency,
         "token_measurement_available": bool(answer_result and answer_result.token_usage.get("usage_known")),
         "provider_latency_seconds": answer_result.latency_seconds if answer_result else None,
         "elapsed_seconds": elapsed, "shared_operations_used": state.budget.tool_calls,
         "budget": asdict(effective_budget), "cost": None, "cost_measurement_available": False},
        runtime, None, elapsed,
        {"strategy": resolved_strategy_name, "retrieval_policy": retrieval_policy,
         "indexing_config": "ua009a-text-source-title-v1",
         "index_reused": investigator._last_integrated_index_reused,
         "index_build_seconds": investigator._last_integrated_index_build_seconds,
         "selector_version": entity_details.get("selector_version"),
         "selection_latency_seconds": strategy.selection_latency_seconds,
         "initial_retrieval_size": initial_size, "follow_up_passage_budget": follow_up_size,
         "follow_up_rounds": int(follow_up_size > 0),
         "follow_up_query_rule": ("none; initial-only action" if retrieval_policy == "initial_only"
             else "original question" if retrieval_policy == "ordinary"
             else "question plus selected title; original-question fallback"),
         "reader_prompt_version": UA006A_DIRECT_ANSWER_PROMPT_VERSION,
         "effective_budget": asdict(effective_budget)},
        generation, {"version": UA006A_DIRECT_ANSWER_PROMPT_VERSION,
            "sha256": None if answer_result is None else answer_result.prompt_sha256},
        tuple(evidence), None if answer_result is None else answer_result.to_dict(),
        {"selection": entity_details, "reader_candidate": None if answer_result is None else answer_result.to_dict(),
         "follow_up_retrieval_failure": strategy.retrieval_failure,
         "budget_failure": budget_failure, "semantic_correctness": "not_assessed"})
