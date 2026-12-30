"""Deterministic strategy implementations sharing the same controller."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace

from .contracts import AgentState, DecisionAction, EvidenceReference, PlannedAction, ToolResult
from .decision_policy import ConservativePolicy, DecisionPolicy
from .evidence_context import EvidenceContext, build_evidence_context
from .reasoning import (
    INVESTIGATOR_FIXED_PROMPT_VERSION,
    INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
    EvidenceGroundedReasoner,
)
from .retrieval_bm25 import tokenize
from .validation import DecisionReport, EvidenceValidator


def _canonical_ref(reference: EvidenceReference) -> str:
    return f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"


def forced_follow_up_query(question: str, evidence_texts: list[str], *, max_terms: int = 4) -> str:
    """Build the v2 label-blind query from question and content, excluding adapter prefixes."""
    question_terms = set(tokenize(question))
    content_terms: Counter[str] = Counter()
    for text in evidence_texts:
        content = text.strip()
        if content.casefold().startswith("source:") and ". sentence:" in content.casefold():
            _, content = re.split(r"\.\s*sentence:\s*", content, maxsplit=1, flags=re.IGNORECASE)
        content_terms.update(term for term in tokenize(content)
                             if len(term) > 3 and term not in question_terms)
    extra_terms = [term for term, _ in sorted(content_terms.items(), key=lambda item: (-item[1], item[0]))[:max_terms]]
    return " ".join((question, *extra_terms))


def _nonnegative_int(value: object) -> int | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if not isinstance(value, (int, str)):
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed is not None and parsed >= 0 else None


def _append_prompt_identity(payload: dict[str, object], reasoner: EvidenceGroundedReasoner,
                            rendered_hash: object) -> None:
    current = payload.get("reasoning_prompt_identities", ())
    identities = list(current) if isinstance(current, (tuple, list)) else []
    identities.append((reasoner.prompt_variant, reasoner.prompt_content_sha256,
                       rendered_hash if isinstance(rendered_hash, str) else None))
    payload["reasoning_prompt_identities"] = tuple(identities)


def _mark_reasoning_rejection(payload: object, reason: str) -> None:
    if isinstance(payload, dict):
        payload["reasoning_failure_code"] = reason


def _append_model_call_event(
    payload: dict[str, object], reasoner: EvidenceGroundedReasoner, *,
    provider_invoked: bool, validation_outcome: str,
    provider_response_received: bool | None = None,
    failure_code: str | None = None,
    rendered_prompt_sha256: str | None = None,
    estimated_prompt_tokens: int | None = None,
    requested_output_tokens: int | None = None,
    raw_model_output: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    token_usage_known: bool | None = None,
    latency_seconds: float | None = None,
    visible_evidence_ids: tuple[str, ...] = (),
    provisional_candidate: Mapping[str, object] | None = None,
) -> None:
    events = payload.get("reasoning_call_events")
    output = list(events) if isinstance(events, (tuple, list)) else []
    output.append({
        "provider_invoked": provider_invoked,
        "provider_response_received": provider_response_received,
        "validation_outcome": validation_outcome,
        "failure_code": failure_code,
        "prompt_version": reasoner.prompt_variant,
        "prompt_content_sha256": reasoner.prompt_content_sha256,
        "rendered_prompt_sha256": rendered_prompt_sha256,
        "estimated_prompt_tokens": estimated_prompt_tokens,
        "requested_output_tokens": requested_output_tokens,
        "raw_model_output": raw_model_output,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "token_usage_known": token_usage_known,
        "latency_seconds": latency_seconds,
        "visible_evidence_ids": visible_evidence_ids if provider_invoked else (),
        "provisional_candidate": None if provisional_candidate is None else dict(provisional_candidate),
    })
    payload["reasoning_call_events"] = tuple(output)


@dataclass
class SingleAgentStrategy:
    tool_name: str
    root_id: int
    name: str = "single_agent"
    _called: bool = False

    def next_action(self, state: AgentState) -> PlannedAction:
        if not self._called:
            self._called = True
            return PlannedAction("inspect assigned case evidence", self.tool_name, {"tx_id": self.root_id})
        return PlannedAction("report supported finding", decision=DecisionAction.ACT)

    def observe(self, state: AgentState, result: ToolResult) -> None:
        if result.failure:
            state.uncertainty = {"evidence": "unavailable"}


@dataclass
class FixedPipelineStrategy:
    tool_name: str
    root_id: int
    name: str = "fixed_pipeline"
    stage: int = 0

    def next_action(self, state: AgentState) -> PlannedAction:
        if self.stage == 0:
            self.stage += 1
            state.handoffs.append("planner->evidence_investigator")
            return PlannedAction("planner assigns evidence investigation", decision=DecisionAction.ACQUIRE_INFORMATION)
        if self.stage == 1:
            self.stage += 1
            return PlannedAction("evidence investigator retrieves assigned case", self.tool_name, {"tx_id": self.root_id})
        if self.stage == 2:
            self.stage += 1
            state.handoffs.append("evidence_investigator->verifier")
            return PlannedAction("verifier checks source references", decision=DecisionAction.ACQUIRE_INFORMATION)
        self.stage += 1
        state.handoffs.append("verifier->report_generator")
        return PlannedAction("report verified evidence", decision=DecisionAction.ACT)

    def observe(self, state: AgentState, result: ToolResult) -> None:
        if result.failure:
            state.uncertainty = {"evidence": "unavailable"}


@dataclass
class DynamicRouterStrategy:
    tool_name: str
    root_id: int
    objective: str
    name: str = "dynamic_router"
    routed: bool = False
    _called: bool = False

    def next_action(self, state: AgentState) -> PlannedAction:
        if not self.routed:
            self.routed = True
            if "evidence" in self.objective.lower() or "graph" in self.objective.lower():
                state.handoffs.append("router->evidence_investigator")
            else:
                state.handoffs.append("router->analyst")
        if not self._called:
            self._called = True
            return PlannedAction("router-selected specialist retrieves evidence", self.tool_name, {"tx_id": self.root_id})
        return PlannedAction("router-selected specialist reports bounded result", decision=DecisionAction.ACT)

    def observe(self, state: AgentState, result: ToolResult) -> None:
        if result.failure:
            state.uncertainty = {"evidence": "unavailable"}


@dataclass
class BM25InvestigationStrategy:
    """Bounded iterative search; earlier acquired records retain context priority.

    Retrieval-tool context exclusions are never added to the acquired set. The
    accumulated reasoning context is rebuilt in acquisition order, so later
    records cannot displace earlier records when its limits truncate the tail.
    """

    tool_name: str
    case_id: str
    query: str
    reasoner: EvidenceGroundedReasoner
    top_k: int = 10
    follow_up_top_k: int | None = None
    max_acquisition_rounds: int = 2
    max_reasoning_calls: int = 4
    max_query_chars: int = 512
    max_context_records: int = 64
    max_context_bytes: int = 12_000
    allow_follow_up: bool = True
    force_follow_up_once: bool = False
    policy: DecisionPolicy = field(default_factory=ConservativePolicy)
    name: str = "bm25_investigation"
    _phase: str = "acquire"
    _query: str = ""
    _round_number: int = 0
    _reasoning_calls: int = 0
    _reasoning_requests: int = 0
    _provider_responses: int = 0
    _invalid_model_outputs: int = 0
    _provider_failures: int = 0
    _pre_execution_rejections: int = 0
    _reasoning_latency_seconds: float = 0.0
    _decision: DecisionAction | None = None
    _reason_code: str = ""
    _explanation: str = ""
    _terminal: bool = False
    _seen_queries: set[tuple[str, ...]] = field(default_factory=set)
    _retrieved_ids: set[str] = field(default_factory=set)
    _evidence: dict[str, tuple[EvidenceReference, Mapping[str, object]]] = field(default_factory=dict)
    _visible_ids_previous: tuple[str, ...] = ()
    _visible_ids_ever: set[str] = field(default_factory=set)
    _model_visible_calls: list[tuple[str, ...]] = field(default_factory=list)
    _rounds: list[dict[str, object]] = field(default_factory=list)
    _last_report: DecisionReport | None = None
    _reported_reasoning_tokens: int = 0
    _unknown_reasoning_usage_count: int = 0
    _model_uncertainty: dict[str, object] = field(default_factory=dict)
    _forced_follow_up_done: bool = False
    _forced_follow_up_pending: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.max_acquisition_rounds <= 9:
            raise ValueError("max_acquisition_rounds must be between 1 and 9")
        if not 1 <= self.max_reasoning_calls <= 16:
            raise ValueError("max_reasoning_calls must be between 1 and 16")
        if self.max_query_chars < 1:
            raise ValueError("max_query_chars must be positive")
        self._query = self.query

    @property
    def request_acquisition(self) -> bool:
        return not self._terminal and self._phase == "acquire"

    def next_action(self, state: AgentState) -> PlannedAction:
        if self.request_acquisition:
            query_key = tuple(sorted(set(tokenize(self._query))))
            if query_key in self._seen_queries:
                self._terminate(state, DecisionAction.DEFER, "repeated_query_rejected")
                return self._decision_action()
            self._seen_queries.add(query_key)
            self._round_number += 1
            self._phase = "await_observation"
            purpose = ("retrieve evidence using the fixed follow-up rule"
                       if self._forced_follow_up_pending
                       else f"retrieve evidence in acquisition round {self._round_number}")
            self._forced_follow_up_pending = False
            return PlannedAction(
                purpose,
                self.tool_name,
                {"query": self._query, "case_id": self.case_id,
                 "top_k": self.top_k if self._round_number == 1 or self.follow_up_top_k is None else self.follow_up_top_k},
            )
        if not self._terminal:
            self._terminate(state, DecisionAction.DEFER, "retrieval_not_completed")
        return self._decision_action()

    def _decision_action(self) -> PlannedAction:
        return PlannedAction(
            "finish with the bounded retrieval-grounded decision",
            decision=self._decision or DecisionAction.DEFER,
            reason_code=self._reason_code or "retrieval_decision_unavailable",
        )

    def on_tool_retry(self, state: AgentState, action: PlannedAction) -> None:
        """Re-plan the same bounded retrieval after a retryable tool failure."""
        if action.tool_name != self.tool_name or self._phase != "await_observation":
            return
        query_key = tuple(sorted(set(tokenize(self._query))))
        self._seen_queries.discard(query_key)
        self._round_number = max(0, self._round_number - 1)
        self._phase = "acquire"

    def observe(self, state: AgentState, result: ToolResult) -> None:
        if result.failure is not None:
            state.uncertainty = {"evidence": "unavailable"}
            if not self._evidence:
                self._record_round({}, 0, outcome_code=result.failure.code)
                policy_decision = self.policy.decide(state)
                decision = (DecisionAction.ESCALATE
                            if policy_decision.action is DecisionAction.ACQUIRE_INFORMATION
                            else policy_decision.action)
                self._terminate(state, decision, result.failure.code or policy_decision.reason_code)
                return
            # A failed follow-up does not discard usable evidence from earlier rounds.
            references = tuple(item[0] for item in self._evidence.values())
            records = tuple(item[1] for item in self._evidence.values())
            context = build_evidence_context(
                references, records, snapshot=state.context.observation_snapshot,
                dataset_version=state.context.dataset_version,
                tool_calls=max(1, state.budget.tool_calls - self._reasoning_calls),
                max_records=self.max_context_records, max_bytes=self.max_context_bytes,
            )
            fallback = ToolResult(
                result.tool_name,
                {"evidence_context": context, "retrieval_metadata": {"outcome_code": result.failure.code},
                 "retrieved_references": (), "retrieved_records": (),
                 "retrieved_canonical_ids": (), "acquired_references": (), "acquired_records": ()},
            )
            self.observe(state, fallback)
            if isinstance(result.payload, dict):
                result.payload.update(fallback.payload)
            if self._rounds:
                self._rounds[-1]["acquisition_outcome_code"] = result.failure.code
            return

        evidence_context = result.payload.get("evidence_context")
        if not isinstance(evidence_context, EvidenceContext):
            state.uncertainty = {"evidence": "unavailable"}
            self._record_round({}, 0, outcome_code="invalid_retrieval_context", attempted=True, completed=True)
            self._terminate(state, DecisionAction.DEFER, "invalid_retrieval_context")
            return

        metadata = result.payload.get("retrieval_metadata", {})
        outcome = metadata.get("outcome_code") if isinstance(metadata, dict) else None
        references = result.payload.get("retrieved_references", ())
        records = result.payload.get("retrieved_records", ())
        if not isinstance(references, (tuple, list)) or not isinstance(records, (tuple, list)) or len(references) != len(records):
            self._record_round(metadata, 0, outcome_code="invalid_retrieval_payload", attempted=True, completed=True)
            self._terminate(state, DecisionAction.DEFER, "invalid_retrieval_payload")
            return

        retrieved_ids = tuple(result.payload.get("retrieved_canonical_ids", ()))
        previous_retrieved = set(self._retrieved_ids)
        self._retrieved_ids.update(value for value in retrieved_ids if isinstance(value, str))
        configured_records = result.payload.get("context_max_records", self.max_context_records)
        configured_bytes = result.payload.get("context_max_bytes", self.max_context_bytes)
        context_max_records = min(self.max_context_records, configured_records) if isinstance(configured_records, int) else self.max_context_records
        context_max_bytes = min(self.max_context_bytes, configured_bytes) if isinstance(configured_bytes, int) else self.max_context_bytes

        acquired_references = result.payload.get("acquired_references", ())
        acquired_records = result.payload.get("acquired_records", ())
        if not isinstance(acquired_references, (tuple, list)) or not isinstance(acquired_records, (tuple, list)) or len(acquired_references) != len(acquired_records):
            self._record_round(metadata, 0, outcome_code="invalid_retrieval_payload", attempted=True, completed=True)
            self._terminate(state, DecisionAction.DEFER, "invalid_retrieval_payload")
            return
        newly_acquired = 0
        for reference, record in zip(acquired_references, acquired_records, strict=True):
            if not isinstance(reference, EvidenceReference) or not isinstance(record, Mapping):
                self._record_round(metadata, 0, outcome_code="invalid_retrieval_payload", attempted=True, completed=True)
                self._terminate(state, DecisionAction.DEFER, "invalid_retrieval_payload")
                return
            canonical_id = _canonical_ref(reference)
            if canonical_id not in self._evidence:
                self._evidence[canonical_id] = (reference, record)
                newly_acquired += 1
        self._record_round(metadata, newly_acquired, attempted=True, completed=True)
        if self._rounds:
            self._rounds[-1]["retrieved_canonical_ids"] = tuple(value for value in retrieved_ids if isinstance(value, str))
            self._rounds[-1]["retrieved_unique_count"] = len(set(value for value in retrieved_ids if isinstance(value, str)))
            self._rounds[-1]["retrieval_alias_map"] = result.payload.get("retrieval_alias_map", ())
            self._rounds[-1]["acquired_canonical_ids"] = tuple(_canonical_ref(reference) for reference in acquired_references)
            self._rounds[-1]["acquired_unique_count"] = len(set(_canonical_ref(reference) for reference in acquired_references))
        payload = result.payload
        if isinstance(payload, dict):
            payload["retrieved_passages"] = tuple(
                f"{_canonical_ref(reference)} :: {record.get('text', record)}"
                for reference, record in zip(references, records, strict=True)
                if isinstance(reference, EvidenceReference) and isinstance(record, Mapping)
            )
            payload["acquisition_round"] = self._round_number
            payload["newly_acquired_evidence_count"] = newly_acquired
            payload["retrieved_unique_count"] = len(set(value for value in retrieved_ids if isinstance(value, str)))
            payload["retrieved_new_unique_count"] = len(self._retrieved_ids - previous_retrieved)
            payload["investigation_retrieved_unique_count"] = len(self._retrieved_ids)
            payload["acquired_unique_count"] = len(set(_canonical_ref(reference) for reference in acquired_references))
            payload["investigation_acquired_unique_count"] = len(self._evidence)
            payload["acquired_canonical_ids"] = tuple(self._evidence)
            payload["retrieval_alias_map"] = payload.get("retrieval_alias_map", ())
        state.evidence[:] = [item[0] for item in self._evidence.values()]
        if newly_acquired == 0:
            if self._rounds:
                self._rounds[-1]["acquisition_outcome_code"] = (
                    "context_limit_excluded_all" if references and not acquired_references
                    else "duplicate_evidence" if references else str(outcome or "no_results")
                )
            if not self._evidence:
                self._terminate(state, DecisionAction.DEFER, str(outcome or "no_evidence_available"))
                return

        accumulated_refs = tuple(item[0] for item in self._evidence.values())
        accumulated_records = tuple(item[1] for item in self._evidence.values())
        try:
            accumulated_context = build_evidence_context(
                accumulated_refs,
                accumulated_records,
                snapshot=state.context.observation_snapshot,
                dataset_version=state.context.dataset_version,
                tool_calls=max(1, state.budget.tool_calls - self._reasoning_calls),
                max_records=context_max_records,
                max_bytes=context_max_bytes,
            )
        except (TypeError, ValueError):
            self._terminate(state, DecisionAction.DEFER, "context_limit_excluded_all")
            return
        visible_ids = tuple(_canonical_ref(reference) for reference in accumulated_context.aliases.aliases.values())
        if self._rounds:
            self._rounds[-1]["accumulated_context_excluded_count"] = accumulated_context.omitted_records
            self._rounds[-1]["accumulated_reasoning_context_excluded_count"] = accumulated_context.omitted_records
            self._rounds[-1]["candidate_context_canonical_ids"] = visible_ids
        if isinstance(result.payload, dict):
            result.payload["accumulated_context_excluded_count"] = accumulated_context.omitted_records
        if not accumulated_context.records:
            self._terminate(state, DecisionAction.DEFER, "context_limit_excluded_all")
            return
        self._reasoning_requests += 1
        if isinstance(result.payload, dict):
            result.payload["reasoning_request_count"] = 1
            result.payload["reasoning_call_count"] = 0
            result.payload["reasoning_provider_invoked"] = False
            result.payload["prompt_version"] = self.reasoner.prompt_variant
            result.payload["prompt_content_sha256"] = self.reasoner.prompt_content_sha256
        # Re-evaluate accumulated evidence after empty/duplicate/failed follow-up
        # retrieval. Repeated retrieval is independently bounded by query identity
        # and max_acquisition_rounds.

        if self._reasoning_calls >= self.max_reasoning_calls:
            self._pre_execution_rejections += 1
            _mark_reasoning_rejection(result.payload, "model_call_limit_reached")
            if self._rounds:
                self._rounds[-1]["reasoning_status"] = "budget_rejected"
            self._terminate(state, DecisionAction.DEFER, "reasoning_call_limit_reached")
            return
        if not state.budget.reporting_available():
            self._pre_execution_rejections += 1
            _mark_reasoning_rejection(result.payload, "time_budget_exhausted")
            if self._rounds:
                self._rounds[-1]["reasoning_status"] = "budget_rejected"
            self._terminate(state, DecisionAction.DEFER, "reasoning_time_budget_exhausted")
            return
        remaining_tokens = state.budget.budget.max_tokens - state.budget.tokens
        if remaining_tokens < 1:
            self._pre_execution_rejections += 1
            _mark_reasoning_rejection(result.payload, "token_budget_exhausted")
            if self._rounds:
                self._rounds[-1]["reasoning_status"] = "budget_rejected"
            self._terminate(state, DecisionAction.DEFER, "reasoning_token_budget_exhausted")
            return
        if not state.budget.reserve_tool():
            self._pre_execution_rejections += 1
            _mark_reasoning_rejection(result.payload, "shared_operation_budget_exhausted")
            if self._rounds:
                self._rounds[-1]["reasoning_status"] = "budget_rejected"
            self._terminate(state, DecisionAction.DEFER, "model_call_budget_exhausted")
            return

        previous_visible = set(self._visible_ids_previous)
        new_visible_ids = tuple(value for value in visible_ids if value not in previous_visible)
        self._visible_ids_previous = visible_ids
        reasoning_alias_map = tuple(
            (alias, _canonical_ref(reference))
            for alias, reference in accumulated_context.aliases.aliases.items()
        )
        if self._rounds:
            self._rounds[-1]["model_visible_evidence_ids"] = visible_ids
            self._rounds[-1]["per_round_new_visible_evidence_ids"] = new_visible_ids
            self._rounds[-1]["reasoning_alias_map"] = reasoning_alias_map
        if isinstance(result.payload, dict):
            result.payload["reasoning_call_count"] = 1
            result.payload["reasoning_call_success"] = False
            result.payload["prompt_version"] = self.reasoner.prompt_variant
            result.payload["prompt_content_sha256"] = self.reasoner.prompt_content_sha256
            result.payload["model_visible_canonical_ids"] = visible_ids
            result.payload["model_visible_unique_count"] = len(visible_ids)
            result.payload["investigation_model_visible_unique_count"] = len(self._visible_ids_ever)
            result.payload["reasoning_alias_map"] = reasoning_alias_map
        try:
            reasoning = self.reasoner.reason(
                state.objective,
                accumulated_context,
                max_output_tokens=min(self.reasoner.max_output_tokens, remaining_tokens),
                max_total_tokens=remaining_tokens,
                timeout_seconds=max(0.0, state.budget.budget.max_seconds - state.budget.elapsed_seconds()),
            )
            self._reasoning_calls += 1
            self._reasoning_latency_seconds += reasoning.latency_seconds
        except (RuntimeError, TypeError, ValueError) as exc:
            provider_invoked = getattr(exc, "provider_invoked", False) is True
            if provider_invoked:
                self._reasoning_calls += 1
                self._visible_ids_ever.update(visible_ids)
                self._model_visible_calls.append(visible_ids)
                if getattr(exc, "provider_response_received", False) is True:
                    self._provider_responses += 1
                latency = getattr(exc, "provider_latency_seconds", None)
                if isinstance(latency, (int, float)):
                    self._reasoning_latency_seconds += float(latency)
            else:
                self._pre_execution_rejections += 1
                state.budget.tool_calls = max(0, state.budget.tool_calls - 1)
            if isinstance(result.payload, dict):
                result.payload["reasoning_failure_code"] = str(getattr(exc, "stage", "invalid_output"))
                result.payload["reasoning_provider_invoked"] = provider_invoked
                result.payload["reasoning_call_count"] = 1 if provider_invoked else 0
                latency = getattr(exc, "provider_latency_seconds", None)
                if isinstance(latency, (int, float)):
                    result.payload["reasoning_latency_seconds"] = float(latency)
                prompt_hash = getattr(exc, "rendered_prompt_sha256", None)
                if isinstance(prompt_hash, str):
                    result.payload["rendered_prompt_sha256"] = prompt_hash
                _append_prompt_identity(result.payload, self.reasoner, prompt_hash)
                result.payload["estimated_prompt_tokens"] = getattr(exc, "estimated_prompt_tokens", None)
                result.payload["requested_output_tokens"] = getattr(exc, "requested_output_tokens", None)
            provider_metadata = getattr(exc, "provider_metadata", getattr(exc, "metadata", {}))
            prompt_tokens = _nonnegative_int(provider_metadata.get("prompt_eval_count")) if isinstance(provider_metadata, dict) else None
            output_tokens = _nonnegative_int(provider_metadata.get("eval_count")) if isinstance(provider_metadata, dict) else None
            if prompt_tokens is not None and output_tokens is not None:
                used_tokens = prompt_tokens + output_tokens
                self._reported_reasoning_tokens += used_tokens
                state.reasoning_token_usage = used_tokens
                state.reasoning_token_usage_known = True
                state.budget.tokens += used_tokens
                if isinstance(result.payload, dict):
                    result.payload.update({"reasoning_input_tokens": prompt_tokens,
                                           "reasoning_output_tokens": output_tokens,
                                           "reasoning_total_tokens": used_tokens,
                                           "reasoning_token_usage_known": True})
            elif prompt_tokens is not None or output_tokens is not None:
                used_tokens = (prompt_tokens or 0) + (output_tokens or 0)
                self._reported_reasoning_tokens += used_tokens
                state.reasoning_token_usage = used_tokens
                state.reasoning_token_usage_known = False
                state.budget.tokens += used_tokens
                self._unknown_reasoning_usage_count += 1
                if isinstance(result.payload, dict):
                    result.payload.update({"reasoning_input_tokens": prompt_tokens,
                                           "reasoning_output_tokens": output_tokens,
                                           "reasoning_total_tokens": used_tokens,
                                           "reasoning_token_usage_known": False})
            elif (getattr(exc, "provider_usage_known", False) is True
                  and isinstance(getattr(exc, "provider_tokens", None), int)
                  and getattr(exc, "provider_tokens") >= 0):
                used_tokens = getattr(exc, "provider_tokens")
                self._reported_reasoning_tokens += used_tokens
                state.reasoning_token_usage = used_tokens
                state.reasoning_token_usage_known = True
                state.budget.tokens += used_tokens
                if isinstance(result.payload, dict):
                    result.payload.update({"reasoning_total_tokens": used_tokens,
                                           "reasoning_token_usage_known": True})
            elif provider_invoked:
                self._unknown_reasoning_usage_count += 1
            state.uncertainty = {"evidence": "unavailable"}
            error_text = str(exc)
            failure_stage = getattr(exc, "stage", None)
            if self._rounds:
                self._rounds[-1]["raw_model_output"] = getattr(exc, "raw_output", None)
                self._rounds[-1]["model_proposal"] = getattr(exc, "model_proposal", None)
                self._rounds[-1]["requested_evidence"] = getattr(exc, "requested_evidence", None)
                self._rounds[-1]["rendered_prompt_sha256"] = getattr(exc, "rendered_prompt_sha256", None)
            if failure_stage == "prompt_budget_rejected":
                termination_reason = "prompt_budget_rejected"
                if isinstance(result.payload, dict):
                    result.payload["reasoning_failure_code"] = termination_reason
                if self._rounds:
                    self._rounds[-1]["reasoning_status"] = "budget_rejected"
            elif failure_stage == "generation_limit":
                termination_reason = "generation_limit_truncated"
                self._invalid_model_outputs += 1
                if self._rounds:
                    self._rounds[-1]["reasoning_status"] = "truncated"
                    self._rounds[-1]["invalid_model_output_failure"] = True
                    self._rounds[-1]["raw_model_output"] = getattr(exc, "raw_output", "")
                    self._rounds[-1]["model_proposal"] = getattr(exc, "model_proposal", None)
                    self._rounds[-1]["requested_evidence"] = getattr(exc, "requested_evidence", None)
                    self._rounds[-1]["generation_limit_truncated"] = True
            elif failure_stage in {"json_decoding", "response_extraction", "malformed_response"}:
                termination_reason = "invalid_model_report"
                self._invalid_model_outputs += 1
                if self._rounds:
                    self._rounds[-1]["reasoning_status"] = "invalid"
                    self._rounds[-1]["invalid_model_output_failure"] = True
                    self._rounds[-1]["raw_model_output"] = getattr(exc, "raw_output", "")
                    self._rounds[-1]["model_proposal"] = getattr(exc, "model_proposal", None)
                    self._rounds[-1]["requested_evidence"] = getattr(exc, "requested_evidence", None)
            elif failure_stage is not None:
                termination_reason = "reasoning_failure"
                self._provider_failures += 1
                if self._rounds:
                    self._rounds[-1]["reasoning_status"] = "provider_failure"
            else:
                termination_reason = "invalid_model_report"
                if provider_invoked:
                    self._invalid_model_outputs += 1
                if self._rounds:
                    self._rounds[-1]["reasoning_status"] = "invalid"
                    self._rounds[-1]["invalid_model_output_failure"] = True
                    self._rounds[-1]["raw_model_output"] = getattr(exc, "raw_output", "")
                    self._rounds[-1]["model_proposal"] = getattr(exc, "model_proposal", None)
                    self._rounds[-1]["requested_evidence"] = getattr(exc, "requested_evidence", None)
            if self._rounds:
                self._rounds[-1]["model_visible_evidence_ids"] = visible_ids if provider_invoked else ()
                self._rounds[-1]["prompt_evidence_candidate_ids"] = visible_ids
                self._rounds[-1]["possible_provider_context_overflow_or_truncation"] = True
                self._rounds[-1]["pre_inference_prompt_budget_rejected"] = termination_reason == "prompt_budget_rejected"
            if isinstance(result.payload, dict):
                metadata = getattr(exc, "provider_metadata", getattr(exc, "metadata", {}))
                input_tokens = _nonnegative_int(metadata.get("prompt_eval_count")) if isinstance(metadata, dict) else None
                output_tokens = _nonnegative_int(metadata.get("eval_count")) if isinstance(metadata, dict) else None
                response_received = provider_invoked and failure_stage not in {"provider", "request", "request_capture"}
                _append_model_call_event(
                    result.payload, self.reasoner, provider_invoked=provider_invoked,
                    provider_response_received=response_received,
                    validation_outcome=("invalid" if response_received else
                                        "provider_failure" if provider_invoked else "pre_execution_rejected"),
                    failure_code=termination_reason,
                    rendered_prompt_sha256=getattr(exc, "rendered_prompt_sha256", None),
                    estimated_prompt_tokens=getattr(exc, "estimated_prompt_tokens", None),
                    requested_output_tokens=getattr(exc, "requested_output_tokens", None),
                    raw_model_output=getattr(exc, "raw_output", None),
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    total_tokens=(input_tokens + output_tokens) if input_tokens is not None and output_tokens is not None else getattr(exc, "provider_tokens", None),
                    token_usage_known=(input_tokens is not None and output_tokens is not None) or getattr(exc, "provider_usage_known", None),
                    latency_seconds=getattr(exc, "provider_latency_seconds", None),
                    visible_evidence_ids=visible_ids if provider_invoked else (),
                )
            self._terminate(
                state, DecisionAction.DEFER, termination_reason,
                error_text if termination_reason == "reasoning_failure" else "",
            )
            return

        self._visible_ids_ever.update(visible_ids)
        self._model_visible_calls.append(visible_ids)
        if isinstance(result.payload, dict):
            result.payload["reasoning_call_success"] = True
            result.payload["reasoning_call_count"] = 1
            result.payload["reasoning_provider_invoked"] = True
            result.payload["rendered_prompt_sha256"] = reasoning.rendered_prompt_sha256
            _append_prompt_identity(result.payload, self.reasoner, reasoning.rendered_prompt_sha256)
            result.payload["estimated_prompt_tokens"] = reasoning.estimated_prompt_tokens
            result.payload["requested_output_tokens"] = reasoning.requested_output_tokens
            result.payload["reasoning_input_tokens"] = reasoning.input_tokens
            result.payload["reasoning_output_tokens"] = reasoning.output_tokens
            result.payload["reasoning_total_tokens"] = reasoning.total_tokens
            result.payload["reasoning_token_usage_known"] = reasoning.token_usage_known
            result.payload["reasoning_latency_seconds"] = reasoning.latency_seconds
            _append_model_call_event(
                result.payload, self.reasoner, provider_invoked=True,
                provider_response_received=True, validation_outcome="valid",
                rendered_prompt_sha256=reasoning.rendered_prompt_sha256,
                estimated_prompt_tokens=reasoning.estimated_prompt_tokens,
                requested_output_tokens=reasoning.requested_output_tokens,
                raw_model_output=reasoning.raw_output,
                input_tokens=reasoning.input_tokens, output_tokens=reasoning.output_tokens,
                total_tokens=reasoning.total_tokens, token_usage_known=reasoning.token_usage_known,
                latency_seconds=reasoning.latency_seconds, visible_evidence_ids=visible_ids,
                provisional_candidate=(asdict(reasoning.provisional_candidate)
                                       if reasoning.provisional_candidate is not None else None),
            )
        self._provider_responses += 1
        report = reasoning.report
        if self._rounds:
            self._rounds[-1]["reasoning_status"] = "completed"
            self._rounds[-1]["raw_model_output"] = reasoning.raw_output
            self._rounds[-1]["model_proposal"] = report.decision.value
            self._rounds[-1]["requested_evidence"] = list(report.requested_evidence)
            self._rounds[-1]["rendered_prompt_sha256"] = reasoning.rendered_prompt_sha256
            self._rounds[-1]["model_visible_evidence_ids"] = visible_ids
            self._rounds[-1]["prompt_evidence_candidate_ids"] = visible_ids
            self._rounds[-1]["actual_prompt_tokens"] = reasoning.input_tokens
            self._rounds[-1]["context_truncated"] = accumulated_context.truncated
            self._rounds[-1]["context_omitted_records"] = accumulated_context.omitted_records
            self._rounds[-1]["provider_finish_reason"] = reasoning.finish_reason
            self._rounds[-1]["provider_done_reason"] = reasoning.provider_done_reason
            self._rounds[-1]["possible_provider_context_overflow_or_truncation"] = bool(
                accumulated_context.truncated or not reasoning.input_tokens
                or reasoning.finish_reason == "length" or reasoning.provider_done_reason == "length"
            )
        state.reasoning_token_usage = reasoning.total_tokens
        state.reasoning_token_usage_known = reasoning.token_usage_known
        if reasoning.token_usage_known and reasoning.total_tokens is not None:
            self._reported_reasoning_tokens += reasoning.total_tokens
            state.budget.tokens += reasoning.total_tokens
            if reasoning.total_tokens > remaining_tokens:
                self._terminate(state, DecisionAction.DEFER, "reasoning_token_budget_exceeded")
                return
        else:
            partial_usage = (reasoning.input_tokens or 0) + (reasoning.output_tokens or 0)
            if partial_usage:
                self._reported_reasoning_tokens += partial_usage
                state.budget.tokens += partial_usage
            self._unknown_reasoning_usage_count += 1
        if not state.budget.reporting_available():
            self._terminate(state, DecisionAction.DEFER, "reasoning_time_budget_exhausted")
            return
        self._last_report = report
        if self._rounds:
            self._rounds[-1]["claims"] = tuple({
                "text": claim.text,
                "canonical_evidence_ids": tuple(_canonical_ref(reference) for reference in claim.references),
                "citations_present": claim.citations_present,
                "citation_ids_valid": claim.citation_ids_valid,
                "citations_visible": claim.citations_visible,
                "semantic_support": claim.semantic_support.value,
                "model_reported_support": claim.model_reported_support,
            } for claim in report.claims)
        state.uncertainty = reasoning.uncertainty
        if reasoning.provisional_candidate is not None:
            state.provisional_candidate = asdict(reasoning.provisional_candidate)
        self._model_uncertainty = dict(reasoning.uncertainty)
        if report.decision is DecisionAction.ACQUIRE_INFORMATION:
            if not self.allow_follow_up:
                self._terminate(state, DecisionAction.DEFER, "fixed_retrieval_complete", report.explanation)
                return
            query = self._validated_follow_up(report)
            if query is None:
                self._terminate(state, DecisionAction.DEFER, "malformed_follow_up_query", report.explanation)
                return
            query_key = tuple(sorted(set(tokenize(query))))
            if query_key in self._seen_queries:
                is_unified_investigator = self.reasoner.prompt_variant in {
                    INVESTIGATOR_FIXED_PROMPT_VERSION, INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
                }
                if not is_unified_investigator:
                    self._terminate(state, DecisionAction.DEFER, "repeated_query_rejected", report.explanation)
                elif report.claims:
                    candidate = replace(report, decision=DecisionAction.ACT, requested_evidence=())
                    try:
                        self.reasoner.validate_no_question_echo(state.objective, candidate)
                        candidate = EvidenceValidator().validate_decision_report(candidate)
                    except ValueError:
                        self._terminate(state, DecisionAction.DEFER, "repeated_query_rejected", report.explanation)
                    else:
                        self._terminate(state, DecisionAction.ACT, "repeated_query_candidate_retained",
                                        report.explanation, candidate)
                else:
                    terminal_report = self._terminal_reason_over_accumulated_evidence(
                        state, result, accumulated_context,
                    )
                    if terminal_report is None:
                        self._terminate(state, DecisionAction.DEFER, "repeated_query_rejected", report.explanation)
                    else:
                        decision = (terminal_report.decision
                                    if terminal_report.decision is not DecisionAction.ACQUIRE_INFORMATION
                                    else DecisionAction.DEFER)
                        terminal_report = replace(terminal_report, decision=decision, requested_evidence=())
                        self._terminate(state, decision, "repeated_query_terminal_reasoning",
                                        terminal_report.explanation or report.explanation, terminal_report)
                return
            if self._reasoning_calls >= self.max_reasoning_calls:
                self._terminate(state, DecisionAction.DEFER, "reasoning_call_limit_reached", report.explanation)
                return
            if not state.budget.reporting_available():
                self._terminate(state, DecisionAction.DEFER, "reasoning_time_budget_exhausted", report.explanation)
                return
            if state.budget.tokens >= state.budget.budget.max_tokens:
                self._terminate(state, DecisionAction.DEFER, "reasoning_token_budget_exhausted", report.explanation)
                return
            if self._round_number >= self.max_acquisition_rounds:
                converted = replace(report, decision=DecisionAction.DEFER, claims=(), requested_evidence=())
                converted = EvidenceValidator().validate_decision_report(converted)
                self._terminate(state, DecisionAction.DEFER, "retrieval_limit_reached", report.explanation, converted)
                return
            self._query = query
            self._phase = "acquire"
            state.decision = DecisionAction.ACQUIRE_INFORMATION
            state.decision_reason = "follow_up_acquisition_requested"
            state.decision_explanation = report.explanation
            return

        if (self.force_follow_up_once and not self._forced_follow_up_done
                and self._round_number == 1 and self.allow_follow_up
                and self.max_acquisition_rounds > 1):
            evidence_texts = [str(record.get("text", "")) for _, record in self._evidence.values()]
            self._query = forced_follow_up_query(state.objective, evidence_texts)[:self.max_query_chars]
            if tuple(sorted(set(tokenize(self._query)))) not in self._seen_queries:
                self._forced_follow_up_done = True
                self._forced_follow_up_pending = True
                self._phase = "acquire"
                state.decision = DecisionAction.ACQUIRE_INFORMATION
                state.decision_reason = "forced_follow_up_rule"
                state.decision_explanation = "One label-blind retrieval was scheduled by the fixed query expansion rule."
                return

        combined = report
        try:
            combined = EvidenceValidator().validate_decision_report(combined)
        except ValueError:
            self._terminate(state, DecisionAction.DEFER, "invalid_final_decision_report", report.explanation)
            return
        self._terminate(state, report.decision, f"decision_{report.decision.value.lower()}", report.explanation or report.escalation_reason, combined)

    def _validated_follow_up(self, report: DecisionReport) -> str | None:
        requests = report.requested_evidence
        if len(requests) != 1:
            return None
        query = requests[0]
        if not isinstance(query, str):
            return None
        query = query.strip()
        if not query or len(query) > self.max_query_chars or not tokenize(query):
            return None
        return query

    def _terminal_reason_over_accumulated_evidence(
        self, state: AgentState, tool_result: ToolResult, context: EvidenceContext,
    ) -> DecisionReport | None:
        """Make one fixed-mode terminal call after a repeated retrieval request."""
        self._reasoning_requests += 1
        if not state.budget.reporting_available() or self._reasoning_calls >= self.max_reasoning_calls:
            self._pre_execution_rejections += 1
            return None
        remaining_tokens = state.budget.budget.max_tokens - state.budget.tokens
        if remaining_tokens < 1 or not state.budget.reserve_tool():
            self._pre_execution_rejections += 1
            return None
        reasoner = EvidenceGroundedReasoner(
            self.reasoner.provider, validator=self.reasoner.validator,
            max_output_tokens=self.reasoner.max_output_tokens,
            prompt_variant=INVESTIGATOR_FIXED_PROMPT_VERSION,
        )
        try:
            reasoning = reasoner.reason(
                state.objective, context,
                max_output_tokens=min(reasoner.max_output_tokens, remaining_tokens),
                max_total_tokens=remaining_tokens,
                timeout_seconds=max(0.0, state.budget.budget.max_seconds - state.budget.elapsed_seconds()),
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            provider_invoked = getattr(exc, "provider_invoked", False) is True
            if provider_invoked:
                self._reasoning_calls += 1
                visible_ids = tuple(_canonical_ref(reference) for reference in context.aliases.aliases.values())
                self._visible_ids_ever.update(visible_ids)
                self._model_visible_calls.append(visible_ids)
                stage = getattr(exc, "stage", None)
                if stage in {"generation_limit", "json_decoding", "response_extraction", "malformed_response"}:
                    self._provider_responses += 1
                    self._invalid_model_outputs += 1
                elif stage is None:
                    self._provider_responses += 1
                    self._invalid_model_outputs += 1
                else:
                    self._provider_failures += 1
                metadata = getattr(exc, "provider_metadata", getattr(exc, "metadata", {}))
                input_tokens = _nonnegative_int(metadata.get("prompt_eval_count")) if isinstance(metadata, dict) else None
                output_tokens = _nonnegative_int(metadata.get("eval_count")) if isinstance(metadata, dict) else None
                reported_tokens = getattr(exc, "provider_tokens", None)
                if input_tokens is not None or output_tokens is not None:
                    partial = (input_tokens or 0) + (output_tokens or 0)
                    self._reported_reasoning_tokens += partial
                    state.budget.tokens += partial
                    self._unknown_reasoning_usage_count += int(input_tokens is None or output_tokens is None)
                elif getattr(exc, "provider_usage_known", False) is True and isinstance(reported_tokens, int):
                    self._reported_reasoning_tokens += reported_tokens
                    state.budget.tokens += reported_tokens
                else:
                    self._unknown_reasoning_usage_count += 1
                latency = getattr(exc, "provider_latency_seconds", None)
                if isinstance(latency, (int, float)):
                    self._reasoning_latency_seconds += float(latency)
            else:
                state.budget.tool_calls = max(0, state.budget.tool_calls - 1)
                self._pre_execution_rejections += 1
            if isinstance(tool_result.payload, dict):
                request_count = tool_result.payload.get("reasoning_request_count", 0)
                call_count = tool_result.payload.get("reasoning_call_count", 0)
                tool_result.payload["reasoning_request_count"] = (request_count if isinstance(request_count, int) else 0) + 1
                tool_result.payload["reasoning_call_count"] = (call_count if isinstance(call_count, int) else 0) + int(provider_invoked)
                tool_result.payload["reasoning_provider_invoked"] = provider_invoked
                tool_result.payload["reasoning_failure_code"] = str(getattr(exc, "stage", "invalid_output"))
                latency = getattr(exc, "provider_latency_seconds", None)
                if isinstance(latency, (int, float)):
                    tool_result.payload["reasoning_latency_seconds"] = float(latency)
                _append_prompt_identity(tool_result.payload, reasoner, getattr(exc, "rendered_prompt_sha256", None))
                metadata = getattr(exc, "provider_metadata", getattr(exc, "metadata", {}))
                input_tokens = _nonnegative_int(metadata.get("prompt_eval_count")) if isinstance(metadata, dict) else None
                output_tokens = _nonnegative_int(metadata.get("eval_count")) if isinstance(metadata, dict) else None
                stage = getattr(exc, "stage", None)
                response_received = provider_invoked and stage != "request"
                _append_model_call_event(
                    tool_result.payload, reasoner, provider_invoked=provider_invoked,
                    provider_response_received=response_received,
                    validation_outcome="invalid" if response_received else ("provider_failure" if provider_invoked else "pre_execution_rejected"),
                    failure_code=str(stage or "invalid_output"),
                    rendered_prompt_sha256=getattr(exc, "rendered_prompt_sha256", None),
                    estimated_prompt_tokens=getattr(exc, "estimated_prompt_tokens", None),
                    requested_output_tokens=getattr(exc, "requested_output_tokens", None),
                    raw_model_output=getattr(exc, "raw_output", None),
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    total_tokens=(input_tokens + output_tokens) if input_tokens is not None and output_tokens is not None else getattr(exc, "provider_tokens", None),
                    token_usage_known=(input_tokens is not None and output_tokens is not None) or getattr(exc, "provider_usage_known", None),
                    latency_seconds=getattr(exc, "provider_latency_seconds", None),
                    visible_evidence_ids=visible_ids if provider_invoked else (),
                )
            return None
        self._reasoning_calls += 1
        self._provider_responses += 1
        visible_ids = tuple(_canonical_ref(reference) for reference in context.aliases.aliases.values())
        self._visible_ids_ever.update(visible_ids)
        self._model_visible_calls.append(visible_ids)
        self._reasoning_latency_seconds += reasoning.latency_seconds
        if reasoning.token_usage_known and reasoning.total_tokens is not None:
            self._reported_reasoning_tokens += reasoning.total_tokens
            state.budget.tokens += reasoning.total_tokens
        else:
            partial = (reasoning.input_tokens or 0) + (reasoning.output_tokens or 0)
            self._reported_reasoning_tokens += partial
            state.budget.tokens += partial
            self._unknown_reasoning_usage_count += 1
        if isinstance(tool_result.payload, dict):
            tool_result.payload["reasoning_request_count"] = (tool_result.payload.get("reasoning_request_count", 0) or 0) + 1
            tool_result.payload["reasoning_call_count"] = (tool_result.payload.get("reasoning_call_count", 0) or 0) + 1
            tool_result.payload["reasoning_provider_invoked"] = True
            tool_result.payload["reasoning_call_success"] = True
            tool_result.payload["reasoning_latency_seconds"] = reasoning.latency_seconds
            tool_result.payload["reasoning_input_tokens"] = reasoning.input_tokens
            tool_result.payload["reasoning_output_tokens"] = reasoning.output_tokens
            tool_result.payload["reasoning_total_tokens"] = reasoning.total_tokens
            tool_result.payload["reasoning_token_usage_known"] = reasoning.token_usage_known
            _append_prompt_identity(tool_result.payload, reasoner, reasoning.rendered_prompt_sha256)
            _append_model_call_event(
                tool_result.payload, reasoner, provider_invoked=True,
                provider_response_received=True, validation_outcome="valid",
                rendered_prompt_sha256=reasoning.rendered_prompt_sha256,
                estimated_prompt_tokens=reasoning.estimated_prompt_tokens,
                requested_output_tokens=reasoning.requested_output_tokens,
                raw_model_output=reasoning.raw_output,
                input_tokens=reasoning.input_tokens, output_tokens=reasoning.output_tokens,
                total_tokens=reasoning.total_tokens, token_usage_known=reasoning.token_usage_known,
                latency_seconds=reasoning.latency_seconds, visible_evidence_ids=visible_ids,
            )
        if self._rounds:
            self._rounds[-1]["terminal_reasoning_status"] = "completed"
        self._last_report = reasoning.report
        self._model_uncertainty = dict(reasoning.uncertainty)
        return reasoning.report

    def _record_round(
        self,
        metadata: object,
        newly_acquired: int,
        *,
        outcome_code: str | None = None,
        attempted: bool = True,
        completed: bool = True,
    ) -> None:
        fields = metadata if isinstance(metadata, dict) else {}
        self._rounds.append({
            "round": self._round_number,
            "query": self._query,
            "attempted": attempted,
            "completed": completed,
            "outcome_code": outcome_code or fields.get("outcome_code"),
            "acquisition_outcome_code": None,
            "authorized_document_count": fields.get("authorized_document_count"),
            "total_matches": fields.get("total_matches"),
            "returned_matches": fields.get("returned_count"),
            "bm25_scores": fields.get("bm25_scores", ()),
            "bm25_score_semantics": fields.get("bm25_score_semantics"),
            "excluded_by_top_k": fields.get("excluded_by_top_k"),
            "excluded_by_context": fields.get("context_excluded_count"),
            "retrieval_tool_context_excluded_count": fields.get("context_excluded_count"),
            "accumulated_reasoning_context_excluded_count": None,
            "newly_acquired_evidence_count": newly_acquired,
            "retrieved_unique_count": fields.get("returned_count"),
            "retrieved_canonical_ids": (),
            "acquired_canonical_ids": (),
            "acquired_unique_count": None,
            "retrieval_alias_map": (),
            "reasoning_alias_map": (),
            "model_visible_evidence_ids": (),
            "candidate_context_canonical_ids": (),
            "per_round_new_visible_evidence_ids": (),
            "termination_reason": None if completed else outcome_code,
            "claims": (),
            "reasoning_status": "not_invoked",
            "raw_model_output": None,
            "model_proposal": None,
            "requested_evidence": None,
        })

    def _terminate(
        self,
        state: AgentState,
        decision: DecisionAction,
        reason_code: str,
        explanation: str = "",
        report: DecisionReport | None = None,
    ) -> None:
        self._decision = decision
        self._reason_code = reason_code
        self._explanation = explanation
        self._terminal = True
        self._phase = "terminal"
        state.decision = decision
        state.decision_reason = reason_code
        state.decision_explanation = explanation
        if report is None and decision is DecisionAction.DEFER:
            report = DecisionReport(
                DecisionAction.DEFER,
                (),
                explanation,
                (),
                "",
            )
            report = EvidenceValidator().validate_decision_report(report)
        elif decision is DecisionAction.ESCALATE:
            report = DecisionReport(
                DecisionAction.ESCALATE,
                (),
                explanation,
                (),
                explanation or reason_code,
            )
            report = EvidenceValidator().validate_decision_report(report)
        state.decision_report = report
        state.claims[:] = [claim.text for claim in report.claims] if report else []
        state.investigation_summary = {
            "rounds": tuple(dict(row) for row in self._rounds),
            "round_count": len(self._rounds),
            "retrieved_evidence": {"unique_count": len(self._retrieved_ids), "canonical_ids": tuple(sorted(self._retrieved_ids))},
            "acquired_evidence": {"unique_count": len(self._evidence), "canonical_ids": tuple(self._evidence)},
            "model_visible_evidence": {"unique_count": len(self._visible_ids_ever), "canonical_ids": tuple(sorted(self._visible_ids_ever))},
            "evidence_accounting_definitions": {
                "retrieved": "unique canonical IDs returned within per-round top_k",
                "acquired": "unique authorized records retained after retrieval-tool context limits",
                "model_visible": "unique canonical IDs serialized to an actual reasoning invocation",
            },
            "context_ordering": "earlier acquired records retain priority; later records append and are truncated from the tail",
            "unique_evidence_count": len(self._evidence),
            "reasoning_invocation_count": self._reasoning_calls,
            "proposed_decision": self._last_report.decision.value if self._last_report else None,
            "raw_model_output": next((row.get("raw_model_output") for row in reversed(self._rounds) if row.get("invalid_model_output_failure")), None),
            "invalid_model_proposal": next((row.get("model_proposal") for row in reversed(self._rounds) if row.get("invalid_model_output_failure")), None),
            "controller_final_decision": decision.value,
            "reported_reasoning_tokens": self._reported_reasoning_tokens,
            "unknown_reasoning_usage_count": self._unknown_reasoning_usage_count,
            "termination_reason": reason_code,
            "termination_category": (
                "acquisition_budget_exhausted"
                if reason_code in {"resource_budget_exhausted", "acquisition_phase_budget_exhausted"}
                else "retrieval_limit_reached"
                if reason_code == "retrieval_limit_reached"
                else "context_limit_reached"
                if reason_code in {"context_limit_excluded_all", "context_limited"}
                else reason_code
            ),
            "completeness": "bounded_searches_not_exhaustive",
        }
        state.uncertainty = {**dict(state.uncertainty), "retrieval_termination": reason_code}

    def on_controller_termination(self, state: AgentState, reason_code: str) -> None:
        if self._phase == "await_observation":
            self._record_round(
                {},
                0,
                outcome_code=reason_code,
                attempted=True,
                completed=False,
            )
        self._terminate(state, DecisionAction.DEFER, reason_code)
