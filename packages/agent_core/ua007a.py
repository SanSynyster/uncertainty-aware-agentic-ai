"""One-round live requirement-guided adaptive investigation, opt-in through Investigator."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .answer_generation import UA006A_DIRECT_ANSWER_PROMPT_VERSION, AnswerGenerationResult
from .contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    PlannedAction,
    ResourceBudget,
    ToolContract,
    ToolFailure,
    ToolResult,
)
from .controller import ExecutionController, ExecutionTrace, TraceEvent
from .evidence_context import build_evidence_context
from .investigator import InvestigationResult, Investigator
from .providers import OllamaProvider
from .retrieval_bm25 import BM25Result, BM25Retriever
from .structured_requirements import (
    SIMPLIFIED_COVERAGE_PROMPT,
    SIMPLIFIED_COVERAGE_PROMPT_VERSION,
    SIMPLIFIED_COVERAGE_SCHEMA,
    SIMPLIFIED_DECOMPOSITION_PROMPT,
    SIMPLIFIED_DECOMPOSITION_PROMPT_VERSION,
    SIMPLIFIED_DECOMPOSITION_SCHEMA,
    SimpleDecomposition,
    SimpleRequirementCoverage,
    _provider_call,
    canonicalize_simple_decomposition,
    validate_simple_coverage,
)
from .tools import ToolRegistry

ADAPTIVE_POLICY_VERSION = "ua007a-unmet-requirement-one-round-v1"
DEFAULT_ADAPTIVE_BUDGET = ResourceBudget(
    max_iterations=4, max_tool_calls=6, max_retries=0, max_tokens=12_000,
    max_cost=0.0, max_seconds=180.0,
)


def _canonical(reference: EvidenceReference) -> str:
    return f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()


def _meaningful_query(question: str, need: str) -> tuple[bool, str]:
    from .retrieval_bm25 import tokenize
    stop = {"what", "which", "who", "when", "where", "why", "how", "does", "did", "was", "were",
        "are", "is", "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with",
        "information", "evidence", "about", "answer", "question"}
    terms = [term for term in tokenize(need) if term not in stop and (len(term) >= 3 or term.isdigit())]
    query = " ".join(dict.fromkeys((question.strip(), need.strip())))[:512]
    return bool(terms), query


@dataclass
class _QueryTool:
    retriever: BM25Retriever
    contract: ToolContract = ToolContract(
        "adaptive_bm25_search", "One bounded label-blind BM25 retrieval action.",
        ("read_only", "case_scoped", "deduplicated"), ("query", "top_k", "exclude_ids"),
        ("retrieved_passages", "retrieval_metadata", "evidence_canonical_ids"), True)
    last_payload: Mapping[str, Any] | None = None
    last_results: tuple[Any, ...] = ()

    def invoke(self, arguments: dict[str, object], context: ExecutionContext) -> ToolResult:
        query, top_k, excluded = arguments.get("query"), arguments.get("top_k"), arguments.get("exclude_ids", [])
        if not isinstance(query, str) or not query.strip() or not isinstance(top_k, int) or isinstance(top_k, bool):
            return ToolResult(self.contract.name, {}, failure=ToolFailure("invalid_query", "Query is invalid."))
        excluded_ids = {str(value) for value in excluded} if isinstance(excluded, (tuple, list)) else set()
        response = self.retriever.search(query, top_k=min(64, len(self.retriever._documents)))
        candidates = list(response.results)
        duplicates = [row.document_id for row in candidates if row.document_id in excluded_ids]
        selected = [row for row in candidates if row.document_id not in excluded_ids][:top_k]
        payload = {"query": query, "retrieved_passages": [str(row.record.get("text", "")) for row in selected],
            "retrieval_metadata": {"total_matches": response.total_matches,
                "returned_count": len(selected), "candidate_inspections": len(candidates),
                "duplicate_exclusions": len(duplicates), "duplicate_ids": duplicates,
                "outcome_code": response.outcome_code if selected else "no_new_unique_passage"},
            "evidence_canonical_ids": [row.document_id for row in selected],
            "bm25_scores": {row.document_id: row.score for row in selected}}
        self.last_payload = payload
        self.last_results = tuple(selected)
        return ToolResult(self.contract.name, payload, tuple(row.reference for row in selected))


@dataclass
class _OneQueryStrategy:
    tool_name: str
    query: str
    top_k: int
    exclude_ids: tuple[str, ...]
    name: str = "ua007a_bounded_retrieval"
    called: bool = False

    def next_action(self, state: AgentState) -> PlannedAction:
        if self.called:
            return PlannedAction("return from bounded retrieval", decision=DecisionAction.ACT)
        self.called = True
        return PlannedAction("execute one configured BM25 search", self.tool_name,
            {"query": self.query, "top_k": self.top_k, "exclude_ids": self.exclude_ids})

    def observe(self, state: AgentState, result: ToolResult) -> None:
        return None


class _AdaptiveRun:
    def __init__(self, investigator: Investigator, question: str, initial_k: int,
                 followup_k: int, budget: ResourceBudget, max_output_tokens: int,
                 max_model_calls: int) -> None:
        self.investigator = investigator
        self.question = question.strip()
        self.initial_k = initial_k
        self.followup_k = followup_k
        self.budget = budget
        self.max_output_tokens = max_output_tokens
        self.max_model_calls = max_model_calls
        self.model_calls_attempted = 0
        self.ledger = BudgetLedger(budget)
        self.version = f"sha256:{investigator.corpus_sha256}"
        references = tuple(EvidenceReference("configured_corpus", str(row["id"]), "document",
            self.version, 0) for row in investigator.records)
        self.retriever = BM25Retriever(references, investigator.records,
            dataset_version=self.version, snapshot=0)
        self.registry = ToolRegistry()
        self.query_tool = _QueryTool(self.retriever)
        self.registry.register(self.query_tool)
        self.context = ExecutionContext("investigation", self.version, 0, (0,), labels_allowed=False)
        self.trace = ExecutionTrace(ADAPTIVE_POLICY_VERSION)
        self.evidence: list[dict[str, Any]] = []
        self.model_calls: list[dict[str, Any]] = []
        self.retrieval_calls: list[dict[str, Any]] = []
        self.total_tokens = 0
        self.unknown_usage = 0
        self.model_latency = 0.0
        self.retrieval_latency = 0.0

    def retrieve(self, query: str, top_k: int, *, purpose: str) -> list[dict[str, Any]]:
        # A retrieval strategy may not reuse payload/results left by an earlier
        # successful search when the controller blocks this attempt.
        self.query_tool.last_payload = None
        self.query_tool.last_results = ()
        if (not self.ledger.acquisition_available()
                or self.ledger.tool_calls >= self.ledger.budget.max_tool_calls
                or self.ledger.tokens >= self.ledger.budget.max_tokens):
            self.retrieval_calls.append({"purpose": purpose, "status": "budget_exhausted", "query": query,
                "new_evidence_ids": []})
            return []
        before = time.perf_counter()
        state = AgentState(self.question, self.context, self.ledger)
        strategy = _OneQueryStrategy(self.query_tool.contract.name, query, top_k,
            tuple(item["evidence_id"] for item in self.evidence))
        trace = ExecutionController(self.registry).run(state, strategy)
        elapsed = time.perf_counter() - before
        self.retrieval_latency += elapsed
        event = next((item for item in trace.events if item.event == "tool_call"), None)
        tool_executed = any(item.event == "tool_call" for item in trace.events)
        payload: Mapping[str, Any] = (
            self.query_tool.last_payload if tool_executed and self.query_tool.last_payload else {}
        )
        new_items: list[dict[str, Any]] = []
        duplicates = list(payload.get("retrieval_metadata", {}).get("duplicate_ids", []))
        results: tuple[BM25Result, ...] = self.query_tool.last_results if tool_executed else ()
        existing_ids = {str(item["evidence_id"]) for item in self.evidence}
        for row in results:
            if row.document_id in existing_ids:
                continue
            ref: EvidenceReference = row.reference
            new_items.append({"evidence_id": row.document_id, "reference": asdict(ref),
                "content": str(row.record.get("text", "")), "retrieval_score": row.score,
                "acquired_round": 1 if purpose == "initial_retrieval" else 2,
                "visible_in_calls": []})
            if len(new_items) >= top_k:
                break
        self.evidence.extend(new_items)
        metadata = payload.get("retrieval_metadata", {})
        retrieval_record = {"purpose": purpose,
            "status": "executed" if new_items else "empty" if tool_executed else "budget_exhausted",
            "query": query, "candidate_inspections": metadata.get("candidate_inspections", 0),
            "duplicate_exclusions": len(duplicates), "duplicate_ids": duplicates,
            "new_evidence_ids": [item["evidence_id"] for item in new_items],
            "retrieval_scores": {item["evidence_id"]: item["retrieval_score"] for item in new_items},
            "latency_seconds": elapsed}
        self.retrieval_calls.append(retrieval_record)
        if event is not None:
            for traced in trace.events:
                self.trace.events.append(traced)
        self.trace.events.append(TraceEvent(iteration=len(self.trace.events) + 1,
            event="adaptive_retrieval_detail", actor="BM25Retriever", purpose=purpose,
            success=bool(new_items), query=query, evidence_ids=tuple(item["evidence_id"] for item in new_items),
            passages=tuple(item["content"] for item in new_items),
            newly_acquired_evidence_count=len(new_items), outcome_code=str(metadata.get("outcome_code", "empty"))))
        return new_items

    def account(self, result: AnswerGenerationResult) -> None:
        usage = result.token_usage
        tokens = usage.get("total_tokens")
        if isinstance(tokens, int) and not isinstance(tokens, bool):
            self.total_tokens += tokens
            self.ledger.tokens += tokens
        else:
            self.unknown_usage += 1
        if isinstance(result.latency_seconds, (int, float)):
            self.model_latency += float(result.latency_seconds)
        event = TraceEvent(iteration=len(self.trace.events) + 1, event="model_call", actor=result.model_id or "answer_reader",
            purpose="independent evidence-grounded answer generation", success=result.execution_status == "successful_provider_response",
            failure_code=result.execution_status if result.execution_status != "successful_provider_response" else None,
            evidence_count=len(self.evidence), decision="candidate" if result.answer else "unavailable",
            evidence_ids=tuple(item["evidence_id"] for item in self.evidence),
            prompt_version=result.prompt_version, prompt_content_sha256=result.prompt_sha256,
            rendered_prompt_sha256=result.request_sha256, provider_invoked=True,
            provider_response_received=result.execution_status == "successful_provider_response",
            validation_outcome=result.validation_status, raw_model_output=result.raw_model_output,
            input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"), token_usage_known=bool(usage.get("usage_known")),
            reasoning_latency_seconds=result.latency_seconds, visible_evidence_ids=tuple(item["evidence_id"] for item in self.evidence))
        self.trace.events.append(event)
        self.model_calls.append(result.to_dict())

    def answer(self) -> AnswerGenerationResult | None:
        if (self.model_calls_attempted >= self.max_model_calls or not self.ledger.acquisition_available()
                or self.ledger.tokens >= self.ledger.budget.max_tokens
                or not self.ledger.reserve_tool() or not self.evidence):
            return None
        self.model_calls_attempted += 1
        result = self.investigator.generate_answer(self.question, self.evidence,
            max_output_tokens=self.max_output_tokens,
            prompt_version=UA006A_DIRECT_ANSWER_PROMPT_VERSION)
        self.account(result)
        return result

    def assess(self) -> tuple[SimpleDecomposition | None, tuple[SimpleRequirementCoverage, ...] | None,
                           list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []
        decomposition: SimpleDecomposition | None = None
        coverage: tuple[SimpleRequirementCoverage, ...] | None = None
        if self.model_calls_attempted >= self.max_model_calls:
            return None, None, [{"stage": "decomposition", "status": "model_call_budget_exhausted"}]
        if (not self.ledger.acquisition_available() or self.ledger.tokens >= self.ledger.budget.max_tokens
                or not self.ledger.reserve_tool()):
            return None, None, [{"stage": "decomposition", "status": "budget_exhausted"}]
        self.model_calls_attempted += 1
        decomp = _provider_call(self.investigator.provider, SIMPLIFIED_DECOMPOSITION_PROMPT,
            {"question": self.question}, SIMPLIFIED_DECOMPOSITION_SCHEMA, self.max_output_tokens)
        calls.append({"stage": "decomposition", **decomp})
        self._account_structured_call("decomposition", decomp)
        try:
            decomposition = canonicalize_simple_decomposition(decomp["structured"]) \
                if decomp.get("provider_response_received") else None
        except (TypeError, ValueError):
            decomposition = None
        if decomposition is None:
            return None, None, calls
        if self.model_calls_attempted >= self.max_model_calls:
            calls.append({"stage": "coverage", "status": "model_call_budget_exhausted"})
            return decomposition, None, calls
        if (not self.ledger.acquisition_available() or self.ledger.tokens >= self.ledger.budget.max_tokens
                or not self.ledger.reserve_tool()):
            calls.append({"stage": "coverage", "status": "budget_exhausted"})
            return decomposition, None, calls
        refs = [EvidenceReference(**item["reference"]) for item in self.evidence]
        records = [{"id": str(item["reference"]["record_key"]), "text": str(item["content"])} for item in self.evidence]
        ctx = build_evidence_context(refs, records, snapshot=0, dataset_version=self.version,
            tool_calls=1, max_records=24, max_bytes=12_000)
        visible_value = ctx.as_prompt_payload().get("evidence", [])
        visible = visible_value if isinstance(visible_value, list) else []
        alias_map = {str(item["alias"]): _canonical(refs[index]) for index, item in enumerate(visible)
            if isinstance(item, Mapping) and index < len(refs)}
        coverage_payload = {"question": self.question,
            "requirements": [asdict(item) for item in decomposition.requirements],
            "visible_evidence": [{"alias": item["alias"], "text": item["record"].get("text", "")}
                for item in visible if isinstance(item, Mapping)]}
        self.model_calls_attempted += 1
        cover = _provider_call(self.investigator.provider, SIMPLIFIED_COVERAGE_PROMPT,
            coverage_payload, SIMPLIFIED_COVERAGE_SCHEMA, self.max_output_tokens)
        calls.append({"stage": "coverage", **cover})
        self._account_structured_call("coverage", cover)
        try:
            coverage = validate_simple_coverage(cover["structured"], decomposition, alias_map) \
                if cover.get("provider_response_received") else None
        except (TypeError, ValueError):
            coverage = None
        return decomposition, coverage, calls

    def _account_structured_call(self, stage: str, call: Mapping[str, Any]) -> None:
        total = call.get("total_tokens")
        if isinstance(total, int) and not isinstance(total, bool):
            self.total_tokens += total
            self.ledger.tokens += total
        else:
            self.unknown_usage += 1
        latency = call.get("latency_seconds")
        if isinstance(latency, (int, float)):
            self.model_latency += float(latency)
        self.trace.events.append(TraceEvent(iteration=len(self.trace.events) + 1, event="model_call",
            actor="structured_requirement_assessor", purpose=stage, success=bool(call.get("provider_response_received")),
            failure_code=None if call.get("provider_response_received") else str(call.get("status")),
            evidence_count=len(self.evidence), prompt_version=(SIMPLIFIED_DECOMPOSITION_PROMPT_VERSION
                if stage == "decomposition" else SIMPLIFIED_COVERAGE_PROMPT_VERSION),
            rendered_prompt_sha256=call.get("rendered_request_sha256"), provider_invoked=True,
            provider_response_received=bool(call.get("provider_response_received")),
            input_tokens=call.get("input_tokens"), output_tokens=call.get("output_tokens"),
            total_tokens=call.get("total_tokens"), token_usage_known=bool(call.get("token_usage_known")),
            reasoning_latency_seconds=latency, visible_evidence_ids=tuple(item["evidence_id"] for item in self.evidence)))


def run_adaptive_requirement_investigation(investigator: Investigator, question: str, *,
        initial_retrieval_size: int = 5, max_follow_up_passages: int = 3,
        budget: ResourceBudget | None = None, max_output_tokens: int = 384,
        max_model_calls: int = 8) -> InvestigationResult:
    """Retrieve, answer, assess requirements, optionally target once, and retain both candidates."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Investigation question must be non-empty")
    if (isinstance(initial_retrieval_size, bool) or not isinstance(initial_retrieval_size, int)
            or not 1 <= initial_retrieval_size <= 64):
        raise ValueError("Initial retrieval size must be between 1 and 64")
    if (isinstance(max_follow_up_passages, bool) or not isinstance(max_follow_up_passages, int)
            or not 0 <= max_follow_up_passages <= 3):
        raise ValueError("Adaptive follow-up passage cap must be between 0 and 3")
    if isinstance(max_output_tokens, bool) or not 1 <= max_output_tokens <= 384:
        raise ValueError("Output token limit must be between 1 and 384")
    if isinstance(max_model_calls, bool) or not isinstance(max_model_calls, int) or max_model_calls < 1:
        raise ValueError("Model-call limit must be a positive integer")
    selected_budget = budget or ResourceBudget(**asdict(DEFAULT_ADAPTIVE_BUDGET))
    run = _AdaptiveRun(investigator, question, initial_retrieval_size,
        max_follow_up_passages, selected_budget, max_output_tokens, max_model_calls)
    started = time.perf_counter()
    run.retrieve(question.strip(), initial_retrieval_size, purpose="initial_retrieval")
    initial_count = len(run.evidence)
    initial_candidate = run.answer()
    decomposition, coverage, coverage_calls = run.assess()
    unmet = [item for item in coverage or () if item.status in {"unsupported", "partially_supported"}]
    chosen_requirement = unmet[0] if unmet else None
    requirement_by_id = ({item.requirement_id: item for item in decomposition.requirements}
        if decomposition is not None else {})
    candidate_available = bool(initial_candidate and initial_candidate.operationally_accepted)
    selected_need = requirement_by_id[chosen_requirement.requirement_id].information_need if chosen_requirement else ""
    meaningful, follow_query = _meaningful_query(question, selected_need) if chosen_requirement else (False, "")
    should_follow = bool(chosen_requirement and meaningful and max_follow_up_passages > 0
        and run.ledger.acquisition_available() and run.ledger.tool_calls < run.ledger.budget.max_tool_calls
        and run.model_calls_attempted < run.max_model_calls
        and run.ledger.tokens < run.ledger.budget.max_tokens)
    policy_reason = ("unmet_requirement_and_candidate_unavailable" if should_follow and not candidate_available else
        "unmet_requirement_despite_accepted_candidate" if should_follow else
        "coverage_unavailable" if coverage is None else
        "no_specific_unmet_requirement" if not chosen_requirement else
        "unmet_requirement_has_no_meaningful_query" if not meaningful else
        "follow_up_disabled" if max_follow_up_passages == 0 else
        "follow_up_budget_exhausted")
    followup_candidate: AnswerGenerationResult | None = None
    followup_evidence: list[dict[str, Any]] = []
    if should_follow:
        run.retrieve(follow_query, max_follow_up_passages, purpose="requirement_guided_follow_up")
        followup_evidence = run.evidence[initial_count:]
        if followup_evidence:
            followup_candidate = run.answer()
    selected: AnswerGenerationResult | None
    if followup_candidate and followup_candidate.operationally_accepted:
        selected = followup_candidate
        selected_round = 2
    elif initial_candidate and initial_candidate.operationally_accepted:
        selected = initial_candidate
        selected_round = 1
    else:
        selected = followup_candidate if followup_candidate and followup_candidate.candidate_status == "structurally_valid" else initial_candidate
        selected_round = 2 if selected is followup_candidate else 1
    accepted = bool(selected and selected.operationally_accepted)
    answer = selected.answer if accepted and selected else None
    if initial_candidate:
        run.evidence[:initial_count] = [{**item,
            "visible_in_calls": ([1] + ([2] if followup_candidate is not None else []))}
            for item in run.evidence[:initial_count]]
    if followup_evidence:
        run.evidence[initial_count:] = [{**item,
            "visible_in_calls": [2] if followup_candidate is not None else []} for item in followup_evidence]
    initial_text = initial_candidate.answer if initial_candidate else None
    follow_text = followup_candidate.answer if followup_candidate else None
    details = {"policy_version": ADAPTIVE_POLICY_VERSION,
        "initial_candidate": None if initial_candidate is None else initial_candidate.to_dict(),
        "follow_up_candidate": None if followup_candidate is None else followup_candidate.to_dict(),
        "selected_candidate_round": selected_round,
        "candidate_transition": {"initial": initial_text, "follow_up": follow_text,
            "changed": initial_text != follow_text if followup_candidate else False,
            "initial_accepted": bool(initial_candidate and initial_candidate.operationally_accepted),
            "follow_up_accepted": bool(followup_candidate and followup_candidate.operationally_accepted)},
        "requirements": [] if decomposition is None else [asdict(item) for item in decomposition.requirements],
        "requirement_decomposition_available": decomposition is not None,
        "coverage": [] if coverage is None else [asdict(item) for item in coverage],
        "coverage_available": coverage is not None,
        "coverage_calls": coverage_calls,
        "selected_requirement": None if chosen_requirement is None else asdict(chosen_requirement),
        "targeted_query": follow_query if should_follow else None,
        "policy_decision": "retrieve" if should_follow else "stop",
        "policy_reason": policy_reason,
        "retrieval_calls": run.retrieval_calls,
        "semantic_correctness": "not_assessed",
        "annotated_support_prediction": "not_run",
        "expected_retrieval_benefit": "not_estimated"}
    elapsed = time.perf_counter() - started
    provider = investigator.provider
    prompt_meta = {"version": UA006A_DIRECT_ANSWER_PROMPT_VERSION,
        "sha256": (initial_candidate.prompt_sha256 if initial_candidate else None),
        "configuration": {"reader_model": getattr(provider, "model", investigator.model)}}
    runtime: dict[str, Any] = {"provider": "ollama" if isinstance(provider, OllamaProvider) else type(provider).__name__,
        "model": getattr(provider, "model", investigator.model), "endpoint": getattr(provider, "endpoint", None),
        "corpus_sha256": investigator.corpus_sha256, "model_digest": None,
        "ollama_server_version": None, "metadata_status": "not_checked"}
    if isinstance(provider, OllamaProvider):
        try:
            meta = provider.verify_model_metadata()
            model_details = meta.get("details")
            runtime.update({"metadata_status": "available", "model_digest": meta.get("digest"),
                "ollama_server_version": meta.get("ollama_server_version"),
                "model_quantization": model_details.get("quantization_level")
                    if isinstance(model_details, Mapping) else None})
        except Exception as exc:
            runtime.update({"metadata_status": "unavailable", "metadata_error": str(exc)[:200]})
    provider_output_limit = getattr(provider, "num_predict", None)
    effective_output_limit = min(max_output_tokens, provider_output_limit) \
        if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool) else max_output_tokens
    return InvestigationResult(question.strip(), "adaptive_requirement_guided",
        "ACT" if accepted else "DEFER", answer,
        "adaptive_candidate_accepted" if accepted else "no_operationally_accepted_candidate",
        "One requirement-guided retrieval round was allowed; semantic correctness is not assessed.", (), run.trace,
        {"model_calls": run.model_calls_attempted,
         "answer_model_calls": sum(1 for item in run.model_calls),
         "uncertainty_assessment_calls": sum(int(item.get("provider_invocations", 0)) for item in coverage_calls),
         "provider_successes": sum(1 for item in run.model_calls if item["execution_status"] == "successful_provider_response")
            + sum(1 for item in coverage_calls if item.get("provider_response_received")),
         "retrieval_attempts": len(run.retrieval_calls),
         "retrieved_passages": len(run.evidence),
         "tokens": run.total_tokens if run.unknown_usage == 0 else None,
         "known_token_subtotal": run.total_tokens, "unknown_usage_calls": run.unknown_usage,
         "provider_latency_seconds": run.model_latency, "retrieval_latency_seconds": run.retrieval_latency,
         "elapsed_seconds": elapsed, "budget": asdict(selected_budget),
         "budget_tool_calls_used": run.ledger.tool_calls,
         "budget_tokens_used": run.ledger.tokens,
         "cost": None, "cost_measurement_available": False},
        runtime, None, elapsed,
        {"strategy": "adaptive_requirement_guided", "policy_version": ADAPTIVE_POLICY_VERSION,
         "initial_retrieval_size": initial_retrieval_size, "max_follow_up_passages": max_follow_up_passages,
         "max_follow_up_rounds": 1, "reader_prompt_version": UA006A_DIRECT_ANSWER_PROMPT_VERSION,
         "decomposition_prompt_version": SIMPLIFIED_DECOMPOSITION_PROMPT_VERSION,
         "coverage_prompt_version": SIMPLIFIED_COVERAGE_PROMPT_VERSION,
         "configured_application_output_token_limit": max_output_tokens,
         "provider_output_token_limit": provider_output_limit
             if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool) else None,
         "effective_output_token_limit": effective_output_limit,
         "effective_budget": asdict(selected_budget)},
        {"temperature": getattr(provider, "temperature", None), "seed": getattr(provider, "seed", None),
         "num_ctx": getattr(provider, "num_ctx", None), "num_predict": getattr(provider, "num_predict", None),
         "application_output_token_limit": max_output_tokens,
         "provider_output_token_limit": provider_output_limit
             if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool) else None,
         "effective_output_token_limit": effective_output_limit,
         "effective_output_token_limit_status": "application_and_provider_limits"
             if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool)
             else "application_request_limit_provider_unknown"},
        prompt_meta, tuple(run.evidence),
        None if selected is None else {"answer": selected.answer, "citations": list(selected.citations),
            "citation_aliases": list(selected.citation_aliases), "candidate_status": selected.candidate_status,
            "citation_valid_visible": selected.citations_valid_visible,
            "operationally_accepted": selected.operationally_accepted, "selected_round": selected_round}, details)
