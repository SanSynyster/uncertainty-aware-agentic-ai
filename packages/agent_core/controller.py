"""Bounded plan-act-observe-evaluate controller with redacted traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .contracts import (
    AgentState,
    DecisionAction,
    ExecutionStatus,
    PlannedAction,
    ToolResult,
)
from .tools import ToolRegistry


class Strategy(Protocol):
    name: str

    def next_action(self, state: AgentState) -> PlannedAction:
        ...

    def observe(self, state: AgentState, result: ToolResult) -> None:
        ...


@dataclass(frozen=True)
class TraceEvent:
    iteration: int
    event: str
    actor: str
    purpose: str = ""
    tool_name: str | None = None
    success: bool | None = None
    failure_code: str | None = None
    calls: int = 0
    evidence_count: int = 0
    decision: str | None = None
    query: str | None = None
    evidence_ids: tuple[str, ...] = ()
    passages: tuple[str, ...] = ()
    claim_validation: tuple[tuple[str, bool, bool | None, bool | None, str], ...] = ()
    retrieval_total_matches: int | None = None
    retrieval_returned_count: int | None = None
    retrieval_excluded_by_top_k: int | None = None
    context_excluded_count: int | None = None
    context_truncated: bool | None = None
    context_bytes: int | None = None
    budget_tool_calls_used: int = 0
    budget_tool_calls_limit: int = 0
    outcome_code: str | None = None
    authorized_document_count: int | None = None
    query_term_count: int | None = None
    canonical_evidence_ids: tuple[str, ...] = ()
    proposed_decision: str | None = None
    reason_code: str | None = None
    explanation: str = ""
    claim_evidence_ids: tuple[tuple[str, ...], ...] = ()
    reasoning_token_usage: int | None = None
    reasoning_token_usage_known: bool | None = None
    prompt_version: str | None = None
    prompt_content_sha256: str | None = None
    rendered_prompt_sha256: str | None = None
    provider_invoked: bool | None = None
    requested_operations: int = 0
    estimated_prompt_tokens: int | None = None
    requested_output_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    provisional_candidate: dict[str, Any] | None = None
    token_usage_known: bool | None = None
    reasoning_latency_seconds: float | None = None
    prompt_identities: tuple[tuple[str, str, str | None], ...] = ()
    provider_response_received: bool | None = None
    validation_outcome: str | None = None
    raw_model_output: str | None = None
    visible_evidence_ids: tuple[str, ...] = ()
    acquisition_round: int | None = None
    newly_acquired_evidence_count: int | None = None
    investigation_summary: dict[str, Any] = field(default_factory=dict)
    retrieval_alias_map: tuple[tuple[str, str], ...] = ()
    reasoning_alias_map: tuple[tuple[str, str], ...] = ()
    retrieved_unique_count: int | None = None
    acquired_unique_count: int | None = None
    context_retained_unique_count: int | None = None
    context_retained_canonical_ids: tuple[str, ...] = ()
    model_visible_unique_count: int | None = None
    acquired_canonical_ids: tuple[str, ...] = ()
    model_visible_canonical_ids: tuple[str, ...] = ()
    accumulated_context_excluded_count: int | None = None
    investigation_retrieved_unique_count: int | None = None
    investigation_acquired_unique_count: int | None = None
    investigation_model_visible_unique_count: int | None = None


@dataclass
class ExecutionTrace:
    strategy: str
    events: list[TraceEvent] = field(default_factory=list)

    def serialise(self) -> list[dict[str, Any]]:
        return [event.__dict__.copy() for event in self.events]


class ExecutionController:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def run(self, state: AgentState, strategy: Strategy) -> ExecutionTrace:
        state.status = ExecutionStatus.RUNNING
        trace = ExecutionTrace(strategy=strategy.name)
        while state.budget.can_iterate():
            has_acquisition_contract = hasattr(strategy, "request_acquisition")
            requesting_acquisition = bool(getattr(strategy, "request_acquisition", False))
            acquisition_needed = requesting_acquisition if has_acquisition_contract else not state.evidence
            if acquisition_needed and not state.budget.acquisition_available():
                state.phase = "acquisition"
                state.phase_budget_reason = "acquisition_phase_budget_exhausted"
                state.status = ExecutionStatus.DEFERRED
                state.decision = DecisionAction.DEFER
                state.decision_reason = state.phase_budget_reason
                _notify_controller_termination(strategy, state, state.phase_budget_reason)
                trace.events.append(
                    TraceEvent(state.budget.iterations, "phase_budget_exhausted", strategy.name, state.phase, decision="DEFER", reason_code=state.decision_reason, investigation_summary=dict(state.investigation_summary))
                )
                break
            if state.evidence and not requesting_acquisition:
                state.phase = "reporting"
                state.budget.begin_reporting()
                if not state.budget.reporting_available():
                    state.phase_budget_reason = "reporting_phase_budget_exhausted"
                    state.status = ExecutionStatus.DEFERRED
                    state.decision = DecisionAction.DEFER
                    state.decision_reason = state.phase_budget_reason
                    _notify_controller_termination(strategy, state, state.phase_budget_reason)
                    trace.events.append(
                        TraceEvent(state.budget.iterations, "phase_budget_exhausted", strategy.name, state.phase, decision="DEFER", reason_code=state.decision_reason, investigation_summary=dict(state.investigation_summary))
                    )
                    break
            state.budget.iterations += 1
            action = strategy.next_action(state)
            if action.fingerprint in state.action_fingerprints and action.tool_name is not None:
                state.status = ExecutionStatus.FAILED
                trace.events.append(
                    TraceEvent(state.budget.iterations, "repeat_detected", strategy.name, action.purpose)
                )
                break
            state.action_fingerprints.add(action.fingerprint)
            if action.tool_name is None:
                self._finish(state, action)
                trace.events.append(
                    TraceEvent(
                        state.budget.iterations,
                        "decision",
                        strategy.name,
                        action.purpose,
                        decision=state.decision.value if state.decision else None,
                        reason_code=state.decision_reason,
                        explanation=state.decision_explanation,
                        claim_evidence_ids=_state_claim_evidence_ids(state),
                        reasoning_token_usage=state.reasoning_token_usage,
                        reasoning_token_usage_known=state.reasoning_token_usage_known,
                        investigation_summary=dict(state.investigation_summary),
                    )
                )
                if state.decision != DecisionAction.ACQUIRE_INFORMATION:
                    break
                continue
            if not state.budget.reserve_tool():
                state.status = ExecutionStatus.DEFERRED
                state.decision = DecisionAction.DEFER
                state.decision_reason = "resource_budget_exhausted"
                _notify_controller_termination(strategy, state, state.decision_reason)
                trace.events.append(
                    TraceEvent(
                        state.budget.iterations,
                        "budget_exhausted",
                        strategy.name,
                        action.purpose,
                        query=_trace_query(action.arguments),
                        budget_tool_calls_used=state.budget.tool_calls,
                        budget_tool_calls_limit=state.budget.budget.max_tool_calls,
                        reason_code=state.decision_reason,
                        acquisition_round=getattr(strategy, "_round_number", None),
                        newly_acquired_evidence_count=0,
                        investigation_summary=dict(state.investigation_summary),
                    )
                )
                break
            result = self.registry.invoke(action.tool_name, dict(action.arguments), state.context)
            if result.failure and result.failure.retryable and state.budget.retries < state.budget.budget.max_retries:
                state.budget.retries += 1
                state.action_fingerprints.discard(action.fingerprint)
                retry_callback = getattr(strategy, "on_tool_retry", None)
                if callable(retry_callback):
                    retry_callback(state, action)
                trace.events.append(
                    TraceEvent(
                        state.budget.iterations,
                        "retry_scheduled",
                        strategy.name,
                        action.purpose,
                        action.tool_name,
                        False,
                        result.failure.code,
                    )
                )
                continue
            if result.usage_calls != 1 or result.usage_tokens or result.usage_cost:
                state.budget.tool_calls -= 1
                if not state.budget.reserve_tool(result):
                    state.status = ExecutionStatus.DEFERRED
                    state.decision = DecisionAction.DEFER
                    state.decision_reason = "reported_usage_exceeded_budget"
                    _notify_controller_termination(strategy, state, state.decision_reason)
                    break
            retrieval_budget_calls_used = state.budget.tool_calls
            state.observations.append(result.payload)
            state.evidence.extend(result.evidence)
            if result.evidence:
                state.phase = "reporting"
                state.budget.begin_reporting()
            strategy.observe(state, result)
            trace.events.append(
                TraceEvent(
                    state.budget.iterations,
                    "tool_call",
                    strategy.name,
                    action.purpose,
                    action.tool_name,
                    result.failure is None,
                    result.failure.code if result.failure else None,
                    result.usage_calls,
                    len(result.evidence),
                    query=_trace_query(result.payload, fallback=action.arguments),
                    evidence_ids=_trace_evidence_ids(result.payload),
                    passages=_payload_strings(result.payload, "retrieved_passages"),
                    retrieval_total_matches=_trace_int(result.payload, "total_matches"),
                    retrieval_returned_count=_trace_int(result.payload, "returned_count"),
                    retrieval_excluded_by_top_k=_trace_int(result.payload, "excluded_by_top_k"),
                    context_excluded_count=_trace_int(result.payload, "context_excluded_count"),
                    context_truncated=_trace_bool(result.payload, "context_truncated"),
                    context_bytes=_trace_int(result.payload, "context_bytes"),
                    outcome_code=_trace_str(result.payload, "outcome_code"),
                    authorized_document_count=_trace_int(result.payload, "authorized_document_count"),
                    query_term_count=_trace_int(result.payload, "query_term_count"),
                    canonical_evidence_ids=_trace_string_tuple(result.payload, "evidence_canonical_ids"),
                    acquisition_round=_payload_int(result.payload, "acquisition_round"),
                    newly_acquired_evidence_count=_payload_int(result.payload, "newly_acquired_evidence_count"),
                    retrieval_alias_map=_payload_pairs(result.payload, "retrieval_alias_map"),
                    reasoning_alias_map=_payload_pairs(result.payload, "reasoning_alias_map"),
                    retrieved_unique_count=_payload_int(result.payload, "retrieved_unique_count"),
                    acquired_unique_count=_payload_int(result.payload, "acquired_unique_count"),
                    context_retained_unique_count=_payload_int(result.payload, "context_retained_unique_count"),
                    context_retained_canonical_ids=_payload_strings(result.payload, "context_retained_canonical_ids"),
                    model_visible_unique_count=_payload_int(result.payload, "model_visible_unique_count"),
                    acquired_canonical_ids=_payload_strings(result.payload, "acquired_canonical_ids"),
                    model_visible_canonical_ids=_payload_strings(result.payload, "model_visible_canonical_ids"),
                    accumulated_context_excluded_count=_payload_int(result.payload, "accumulated_context_excluded_count"),
                    investigation_retrieved_unique_count=_payload_int(result.payload, "investigation_retrieved_unique_count"),
                    investigation_acquired_unique_count=_payload_int(result.payload, "investigation_acquired_unique_count"),
                    investigation_model_visible_unique_count=_payload_int(result.payload, "investigation_model_visible_unique_count"),
                    investigation_summary=dict(state.investigation_summary),
                    budget_tool_calls_used=retrieval_budget_calls_used,
                    budget_tool_calls_limit=state.budget.budget.max_tool_calls,
                )
            )
            reasoning_calls = _payload_int(result.payload, "reasoning_call_count") or 0
            reasoning_requests = _payload_int(result.payload, "reasoning_request_count") or 0
            invocation_events = _payload_dicts(result.payload, "reasoning_call_events")
            if invocation_events:
                for invocation in invocation_events:
                    trace.events.append(_reasoning_trace_event(
                        state.budget.iterations, strategy.name, invocation,
                        state.budget.tool_calls, state.budget.budget.max_tool_calls,
                    ))
            elif reasoning_requests:
                trace.events.append(TraceEvent(
                    state.budget.iterations,
                    "model_call",
                    strategy.name,
                    "reason over accumulated visible evidence",
                    "reasoner",
                    _payload_bool(result.payload, "reasoning_call_success"),
                    _payload_str(result.payload, "reasoning_failure_code"),
                    calls=reasoning_calls,
                    evidence_count=_payload_int(result.payload, "model_visible_unique_count") or 0,
                    reasoning_token_usage=state.reasoning_token_usage,
                    reasoning_token_usage_known=state.reasoning_token_usage_known,
                    prompt_version=_payload_str(result.payload, "prompt_version"),
                    prompt_content_sha256=_payload_str(result.payload, "prompt_content_sha256"),
                    rendered_prompt_sha256=_payload_str(result.payload, "rendered_prompt_sha256"),
                    provider_invoked=_payload_bool(result.payload, "reasoning_provider_invoked"),
                    requested_operations=reasoning_requests,
                    estimated_prompt_tokens=_payload_int(result.payload, "estimated_prompt_tokens"),
                    requested_output_tokens=_payload_int(result.payload, "requested_output_tokens"),
                    input_tokens=_payload_int(result.payload, "reasoning_input_tokens"),
                    output_tokens=_payload_int(result.payload, "reasoning_output_tokens"),
                    total_tokens=_payload_int(result.payload, "reasoning_total_tokens"),
                    token_usage_known=_payload_bool(result.payload, "reasoning_token_usage_known"),
                    reasoning_latency_seconds=_payload_float(result.payload, "reasoning_latency_seconds"),
                    prompt_identities=_payload_prompt_identities(result.payload),
                    budget_tool_calls_used=state.budget.tool_calls,
                    budget_tool_calls_limit=state.budget.budget.max_tool_calls,
                ))
            if state.decision_report is not None and state.decision_report.claims:
                validations = tuple((
                    claim.text,
                    claim.citations_present,
                    claim.citation_ids_valid,
                    claim.citations_visible,
                    claim.semantic_support.value,
                ) for claim in state.decision_report.claims)
                trace.events.append(TraceEvent(
                    state.budget.iterations, "citation_validation", "evidence_validator",
                    "check citation presence, identity, visibility and semantic assessment",
                    claim_validation=validations,
                ))
        else:
            if getattr(strategy, "_terminal", False):
                trace.events.append(TraceEvent(
                    state.budget.iterations, "decision", strategy.name,
                    "terminal decision reached at the configured iteration boundary",
                    decision=state.decision.value if state.decision else None,
                    reason_code=state.decision_reason,
                    explanation=state.decision_explanation,
                    claim_evidence_ids=_state_claim_evidence_ids(state),
                    investigation_summary=dict(state.investigation_summary),
                ))
                return trace
            proposed = state.decision
            terminal_reason = (
                "time_budget_exhausted"
                if state.budget.elapsed_seconds() > state.budget.budget.max_seconds
                else "iteration_budget_exhausted"
            )
            state.status = ExecutionStatus.DEFERRED
            state.decision = DecisionAction.DEFER
            state.decision_reason = terminal_reason
            _notify_controller_termination(strategy, state, terminal_reason)
            trace.events.append(
                TraceEvent(
                    state.budget.iterations,
                    "terminal_override",
                    strategy.name,
                    terminal_reason,
                    decision=state.decision.value,
                    proposed_decision=proposed.value if proposed else None,
                    reason_code=state.decision_reason,
                    explanation=state.decision_explanation,
                    claim_evidence_ids=_state_claim_evidence_ids(state),
                    reasoning_token_usage=state.reasoning_token_usage,
                    reasoning_token_usage_known=state.reasoning_token_usage_known,
                    investigation_summary=dict(state.investigation_summary),
                )
            )
        return trace

    @staticmethod
    def _finish(state: AgentState, action: PlannedAction) -> None:
        decision = action.decision or DecisionAction.DEFER
        state.decision = decision
        state.decision_reason = action.reason_code or action.purpose
        state.status = {
            DecisionAction.ACT: ExecutionStatus.ACTED,
            DecisionAction.ESCALATE: ExecutionStatus.ESCALATED,
            DecisionAction.DEFER: ExecutionStatus.DEFERRED,
            DecisionAction.ACQUIRE_INFORMATION: ExecutionStatus.RUNNING,
        }[decision]


def _trace_metadata(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        return {}
    metadata = payload.get("retrieval_metadata")
    return metadata if isinstance(metadata, dict) else {}


def _trace_int(payload: object, key: str) -> int | None:
    value = _trace_metadata(payload).get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _payload_int(payload: object, key: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    value = payload.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _payload_bool(payload: object, key: str) -> bool | None:
    value = payload.get(key) if isinstance(payload, dict) else None
    return value if isinstance(value, bool) else None


def _payload_float(payload: object, key: str) -> float | None:
    value = payload.get(key) if isinstance(payload, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _payload_str(payload: object, key: str) -> str | None:
    value = payload.get(key) if isinstance(payload, dict) else None
    return value if isinstance(value, str) else None


def _payload_strings(payload: object, key: str) -> tuple[str, ...]:
    if not isinstance(payload, dict):
        return ()
    values = payload.get(key, ())
    if not isinstance(values, (tuple, list)):
        return ()
    return tuple(value for value in values if isinstance(value, str))


def _payload_pairs(payload: object, key: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(payload, dict):
        return ()
    values = payload.get(key, ())
    if not isinstance(values, (tuple, list)):
        return ()
    return tuple(
        (value[0], value[1])
        for value in values
        if isinstance(value, (tuple, list)) and len(value) == 2 and all(isinstance(part, str) for part in value)
    )


def _payload_prompt_identities(payload: object) -> tuple[tuple[str, str, str | None], ...]:
    if not isinstance(payload, dict):
        return ()
    values = payload.get("reasoning_prompt_identities", ())
    if not isinstance(values, (tuple, list)):
        return ()
    output: list[tuple[str, str, str | None]] = []
    for value in values:
        if (isinstance(value, (tuple, list)) and len(value) == 3
                and isinstance(value[0], str) and isinstance(value[1], str)
                and (value[2] is None or isinstance(value[2], str))):
            output.append((value[0], value[1], value[2]))
    return tuple(output)


def _payload_dicts(payload: object, key: str) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    values = payload.get(key, ())
    return [value for value in values if isinstance(value, dict)] if isinstance(values, (tuple, list)) else []


def _reasoning_trace_event(
    iteration: int, strategy_name: str, invocation: dict[str, Any],
    budget_used: int, budget_limit: int,
) -> TraceEvent:
    provider_invoked = invocation.get("provider_invoked") is True
    version = invocation.get("prompt_version")
    content_hash = invocation.get("prompt_content_sha256")
    rendered_hash = invocation.get("rendered_prompt_sha256")
    identities = ((version, content_hash, rendered_hash),) if isinstance(version, str) and isinstance(content_hash, str) else ()
    visible = invocation.get("visible_evidence_ids", ())
    visible_ids = tuple(value for value in visible if isinstance(value, str)) if isinstance(visible, (tuple, list)) else ()
    return TraceEvent(
        iteration, "model_call", strategy_name,
        "reason over accumulated visible evidence", "reasoner",
        success=invocation.get("validation_outcome") == "valid",
        failure_code=invocation.get("failure_code") if isinstance(invocation.get("failure_code"), str) else None,
        calls=1 if provider_invoked else 0,
        evidence_count=len(visible_ids),
        reasoning_token_usage=invocation.get("total_tokens") if isinstance(invocation.get("total_tokens"), int) else None,
        reasoning_token_usage_known=invocation.get("token_usage_known") if isinstance(invocation.get("token_usage_known"), bool) else None,
        prompt_version=version if isinstance(version, str) else None,
        prompt_content_sha256=content_hash if isinstance(content_hash, str) else None,
        rendered_prompt_sha256=rendered_hash if isinstance(rendered_hash, str) else None,
        provider_invoked=provider_invoked,
        requested_operations=1,
        estimated_prompt_tokens=invocation.get("estimated_prompt_tokens") if isinstance(invocation.get("estimated_prompt_tokens"), int) else None,
        requested_output_tokens=invocation.get("requested_output_tokens") if isinstance(invocation.get("requested_output_tokens"), int) else None,
        input_tokens=invocation.get("input_tokens") if isinstance(invocation.get("input_tokens"), int) else None,
        output_tokens=invocation.get("output_tokens") if isinstance(invocation.get("output_tokens"), int) else None,
        total_tokens=invocation.get("total_tokens") if isinstance(invocation.get("total_tokens"), int) else None,
        provisional_candidate=(invocation.get("provisional_candidate")
                               if isinstance(invocation.get("provisional_candidate"), dict) else None),
        token_usage_known=invocation.get("token_usage_known") if isinstance(invocation.get("token_usage_known"), bool) else None,
        reasoning_latency_seconds=invocation.get("latency_seconds") if isinstance(invocation.get("latency_seconds"), (int, float)) else None,
        prompt_identities=identities,
        provider_response_received=invocation.get("provider_response_received") if isinstance(invocation.get("provider_response_received"), bool) else None,
        validation_outcome=invocation.get("validation_outcome") if isinstance(invocation.get("validation_outcome"), str) else None,
        raw_model_output=invocation.get("raw_model_output") if isinstance(invocation.get("raw_model_output"), str) else None,
        visible_evidence_ids=visible_ids,
        budget_tool_calls_used=budget_used,
        budget_tool_calls_limit=budget_limit,
    )


def _notify_controller_termination(strategy: Strategy, state: AgentState, reason_code: str) -> None:
    callback = getattr(strategy, "on_controller_termination", None)
    if callable(callback):
        callback(state, reason_code)


def _trace_str(payload: object, key: str) -> str | None:
    value = _trace_metadata(payload).get(key)
    return value if isinstance(value, str) else None


def _trace_bool(payload: object, key: str) -> bool | None:
    value = _trace_metadata(payload).get(key)
    return value if isinstance(value, bool) else None


def _trace_query(payload: object, fallback: object = None) -> str | None:
    if isinstance(payload, dict):
        value = payload.get("query")
        if isinstance(value, str):
            return value
    if isinstance(fallback, dict):
        value = fallback.get("query")
        if isinstance(value, str):
            return value
    return None


def _trace_evidence_ids(payload: object) -> tuple[str, ...]:
    if not isinstance(payload, dict):
        return ()
    values = payload.get("evidence_aliases", ())
    if not isinstance(values, (tuple, list)):
        return ()
    return tuple(value for value in values if isinstance(value, str))


def _trace_string_tuple(payload: object, key: str) -> tuple[str, ...]:
    if not isinstance(payload, dict):
        return ()
    values = payload.get(key, ())
    if not isinstance(values, (tuple, list)):
        return ()
    return tuple(value for value in values if isinstance(value, str))


def _state_claim_evidence_ids(state: AgentState) -> tuple[tuple[str, ...], ...]:
    report = state.decision_report
    if report is None:
        return ()
    return tuple(
        tuple(f"{ref.source}:{ref.record_key}:{ref.field}:snapshot:{ref.snapshot}" for ref in claim.references)
        for claim in report.claims
    )
