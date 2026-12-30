"""Application-facing unified investigator over the shared agent-core controller."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .answer_generation import AnswerGenerationResult, generate_evidence_answer
from .contracts import (
    AgentState,
    BudgetLedger,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    ResourceBudget,
)
from .controller import ExecutionController, ExecutionTrace
from .orchestration import BM25InvestigationStrategy
from .provenance import git_commit_sha, git_worktree_dirty
from .providers import LLMProvider, OllamaProvider
from .reasoning import (
    INVESTIGATOR_FIXED_PROMPT_VERSION,
    INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
    MINIMAL_CANDIDATE_PROMPT_VERSION,
    PROVISIONAL_CANDIDATE_PROMPT_VERSION,
    UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
    EvidenceGroundedReasoner,
)
from .retrieval_bm25 import BM25EvidenceTool, BM25Retriever
from .tools import ToolRegistry
from .validation import ValidatedClaim


class InvestigationStrategy(StrEnum):
    FIXED = "fixed"
    ITERATIVE = "iterative"
    ENTITY_CONDITIONED = "entity_conditioned"
    INITIAL_ONLY = "initial_only"
    ORDINARY_CONTINUATION = "ordinary_continuation"


@dataclass(frozen=True)
class InvestigationResult:
    question: str
    strategy: str
    decision: str
    answer: str | None
    reason_code: str
    reason: str
    claims: tuple[ValidatedClaim, ...]
    trace: ExecutionTrace
    resource_usage: Mapping[str, Any]
    runtime_metadata: Mapping[str, Any]
    model_reported_uncertainty: Mapping[str, Any] | None
    elapsed_seconds: float
    execution_configuration: Mapping[str, Any]
    generation_configuration: Mapping[str, Any]
    prompt_identity: Mapping[str, Any]
    evidence: tuple[Mapping[str, Any], ...]
    provisional_candidate: Mapping[str, Any] | None = None
    adaptive_details: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "question": self.question,
            "strategy": self.strategy,
            "decision": self.decision,
            "answer": self.answer,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "claims": [{
                "text": claim.text,
                "citations_present": claim.citations_present,
                "citation_ids_valid": claim.citation_ids_valid,
                "citations_visible": claim.citations_visible,
                "semantic_support": claim.semantic_support.value,
                "model_reported_support": claim.model_reported_support,
                "references": [asdict(ref) for ref in claim.references],
            } for claim in self.claims],
            "trace": self.trace.serialise(),
            "resource_usage": dict(self.resource_usage),
            "runtime_metadata": dict(self.runtime_metadata),
            "model_reported_uncertainty": (None if self.model_reported_uncertainty is None
                                            else {**dict(self.model_reported_uncertainty), "calibrated": False}),
            "elapsed_seconds": self.elapsed_seconds,
            "execution_configuration": dict(self.execution_configuration),
            "generation_configuration": dict(self.generation_configuration),
            "prompt_identity": dict(self.prompt_identity),
            "evidence": [dict(item) for item in self.evidence],
            "provisional_candidate": (None if self.provisional_candidate is None
                                      else dict(self.provisional_candidate)),
        }
        if self.adaptive_details is not None:
            result["adaptive_details"] = dict(self.adaptive_details)
        return result


def load_corpus(path: Path | str) -> tuple[list[dict[str, Any]], str]:
    """Load a JSON array or JSONL corpus of objects with `id` and `text`."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Evidence corpus not found: {source}")
    raw = source.read_bytes()
    try:
        decoded = raw.decode("utf-8")
        try:
            value = json.loads(decoded)
            rows = value if isinstance(value, list) else [value]
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in decoded.splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corpus must be a UTF-8 JSON array or JSONL file: {source}") from exc
    records: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("text"), str):
            raise ValueError(f"Corpus row {index + 1} requires string fields `id` and `text`")
        identifier = row["id"].strip()
        if not identifier or identifier in identifiers:
            raise ValueError(f"Corpus row {index + 1} has a blank or duplicate id")
        identifiers.add(identifier)
        records.append(dict(row))
    if not records:
        raise ValueError("Evidence corpus contains no records")
    return records, hashlib.sha256(raw).hexdigest()


class Investigator:
    """Reusable investigation interface over the shared controller and evidence tools.

    `fixed`, `iterative`, and `entity_conditioned` retain their historical behavior.
    `initial_only` and `ordinary_continuation` are public names for the shared direct-reader
    path used by the matched UA-009B strategies.
    """

    def __init__(
        self,
        corpus_path: Path,
        *,
        provider: LLMProvider | None = None,
        model: str = "qwen3:4b",
        endpoint: str = "http://127.0.0.1:11434/api/chat",
        max_context_records: int = 24,
        max_context_bytes: int = 12_000,
        follow_up_retrieval_size: int = 5,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Reader model must be a non-empty string")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("Provider endpoint must be a non-empty string")
        if (isinstance(max_context_records, bool) or not isinstance(max_context_records, int)
                or max_context_records < 0):
            raise ValueError("max_context_records must be a non-negative integer")
        if (isinstance(max_context_bytes, bool) or not isinstance(max_context_bytes, int)
                or max_context_bytes < 1):
            raise ValueError("max_context_bytes must be a positive integer")
        if (isinstance(follow_up_retrieval_size, bool) or not isinstance(follow_up_retrieval_size, int)
                or not 1 <= follow_up_retrieval_size <= 64):
            raise ValueError("follow_up_retrieval_size must be an integer between 1 and 64")
        self.records, self.corpus_sha256 = load_corpus(self.corpus_path)
        self.model = model
        self.endpoint = endpoint
        self.provider = provider or OllamaProvider(
            model, endpoint=endpoint, num_ctx=8192, num_predict=384,
            timeout_seconds=120, keep_alive="0",
        )
        self.max_context_records = max_context_records
        self.max_context_bytes = max_context_bytes
        self.follow_up_retrieval_size = follow_up_retrieval_size
        self._integrated_bm25_cache: dict[tuple[str, str, str], BM25Retriever] = {}
        self._last_integrated_index_reused = False
        self._last_integrated_index_build_seconds = 0.0

    def integrated_retriever(self, *, indexing_config: str = "ua009a-text-source-title-v1") -> BM25Retriever:
        """Return the shared immutable index used by matched direct-reader policies.

        Only `text` and `source_title` are indexed. The full records remain on
        the Investigator for canonical identity, provenance and entity discovery.
        """
        if not isinstance(indexing_config, str) or not indexing_config.strip():
            raise ValueError("Integrated BM25 indexing configuration must be named")
        serialized = json.dumps(self.records, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        corpus_identity = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        projected_rows: list[dict[str, str]] = []
        for row in self.records:
            title = row.get("source_title", "")
            if title is None:
                title = ""
            if not isinstance(title, str):
                raise ValueError("Integrated BM25 source_title values must be strings or null")
            projected_rows.append({"text": str(row["text"]), "source_title": title})
        projected = tuple(projected_rows)
        projection_identity = hashlib.sha256(json.dumps(projected, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        key = (self.corpus_sha256 + ":" + corpus_identity, indexing_config, projection_identity)
        cached = self._integrated_bm25_cache.get(key)
        if cached is not None:
            self._last_integrated_index_reused = True
            self._last_integrated_index_build_seconds = 0.0
            return cached
        build_started = time.perf_counter()
        version = f"sha256:{self.corpus_sha256}"
        references = tuple(EvidenceReference("configured_corpus", str(row["id"]),
            "document", version, 0) for row in self.records)
        retriever = BM25Retriever(references, projected, dataset_version=version, snapshot=0)
        self._integrated_bm25_cache.clear()
        self._integrated_bm25_cache[key] = retriever
        self._last_integrated_index_reused = False
        self._last_integrated_index_build_seconds = time.perf_counter() - build_started
        return retriever

    def generate_answer(self, question: str, evidence: Sequence[Mapping[str, Any]],
                        *, max_output_tokens: int = 384,
                        prompt_version: str | None = None,
                        timeout_seconds: float | None = None) -> AnswerGenerationResult:
        """Generate one answer observation over an explicit frozen evidence snapshot.

        This method does not retrieve, estimate confidence, choose an action, or
        apply the iterative investigation policy.
        """
        return generate_evidence_answer(self.provider, question, evidence,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            **({"prompt_version": prompt_version} if prompt_version is not None else {}))

    def investigate_adaptive(self, question: str, *, initial_retrieval_size: int = 5,
            max_follow_up_passages: int = 3, budget: ResourceBudget | None = None,
            max_output_tokens: int = 384, max_model_calls: int = 8) -> InvestigationResult:
        """Run the opt-in, one-round requirement-guided adaptive investigation."""
        if self.max_context_records != 24 or self.max_context_bytes != 12_000:
            raise ValueError(
                "adaptive_requirement_guided retains its historical 24-record/12000-byte context; "
                "custom Investigator context limits are not supported for this strategy"
            )
        from .ua007a import run_adaptive_requirement_investigation
        return run_adaptive_requirement_investigation(self, question,
            initial_retrieval_size=initial_retrieval_size,
            max_follow_up_passages=max_follow_up_passages, budget=budget,
            max_output_tokens=max_output_tokens, max_model_calls=max_model_calls)

    def investigate(
        self,
        question: str,
        *,
        strategy: InvestigationStrategy | str = InvestigationStrategy.ITERATIVE,
        budget: ResourceBudget | None = None,
        fixed_retrieval_size: int = 5,
        initial_retrieval_size: int = 5,
        max_follow_up_retrievals: int = 2,
        max_reasoning_calls: int = 8,
        force_follow_up_once: bool = False,
        reasoning_prompt_variant: str | None = None,
        max_output_tokens: int = 384,
        entity_initial_retrieval_size: int = 8,
        entity_follow_up_passages: int = 3,
        entity_retrieval_policy: str = "entity_conditioned",
        initial_passages: int | None = None,
        additional_passages: int | None = None,
    ) -> InvestigationResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Investigation question must be non-empty")
        try:
            selected = InvestigationStrategy(strategy)
        except ValueError as exc:
            supported = ", ".join(item.value for item in InvestigationStrategy)
            raise ValueError(f"Unknown investigation strategy {strategy!r}; choose one of: {supported}") from exc
        if not isinstance(force_follow_up_once, bool):
            raise ValueError("force_follow_up_once must be a boolean")
        if selected in {InvestigationStrategy.FIXED, InvestigationStrategy.ITERATIVE} and (
                initial_passages is not None or additional_passages is not None):
            raise ValueError(
                f"initial_passages/additional_passages are not supported by {selected.value}; "
                "use fixed_retrieval_size, initial_retrieval_size and follow-up options"
            )
        if selected in {InvestigationStrategy.INITIAL_ONLY, InvestigationStrategy.ORDINARY_CONTINUATION}:
            direct_initial_size = 8 if initial_passages is None else initial_passages
            direct_follow_up_size = (0 if selected is InvestigationStrategy.INITIAL_ONLY else 3) \
                if additional_passages is None else additional_passages
            if isinstance(direct_initial_size, bool) or not isinstance(direct_initial_size, int) \
                    or not 1 <= direct_initial_size <= 64:
                raise ValueError("initial_passages must be an integer between 1 and 64")
            if isinstance(direct_follow_up_size, bool) or not isinstance(direct_follow_up_size, int) \
                    or not 0 <= direct_follow_up_size <= 3:
                raise ValueError("additional_passages must be an integer between 0 and 3")
            if selected is InvestigationStrategy.INITIAL_ONLY and direct_follow_up_size != 0:
                raise ValueError("initial_only does not allow additional passages")
            if force_follow_up_once or reasoning_prompt_variant is not None:
                raise ValueError("Direct-reader strategies use the frozen UA-006A prompt and retrieval rule")
            from .ua009a import run_entity_conditioned_investigation
            direct_policy = ("initial_only" if selected is InvestigationStrategy.INITIAL_ONLY else "ordinary")
            return run_entity_conditioned_investigation(self, question,
                initial_size=direct_initial_size, follow_up_size=direct_follow_up_size,
                budget=budget, max_output_tokens=max_output_tokens,
                max_model_calls=max_reasoning_calls,
                retrieval_policy=direct_policy, strategy_name=selected.value)
        if selected is InvestigationStrategy.ENTITY_CONDITIONED:
            if force_follow_up_once:
                raise ValueError("entity_conditioned uses its frozen deterministic follow-up rule")
            if reasoning_prompt_variant is not None:
                raise ValueError("entity_conditioned uses the frozen UA-006A direct-answer prompt")
            from .ua009a import run_entity_conditioned_investigation
            return run_entity_conditioned_investigation(self, question,
                initial_size=(entity_initial_retrieval_size if initial_passages is None else initial_passages),
                follow_up_size=(entity_follow_up_passages if additional_passages is None else additional_passages),
                budget=budget, max_output_tokens=max_output_tokens,
                max_model_calls=max_reasoning_calls,
                retrieval_policy=entity_retrieval_policy)
        if force_follow_up_once and selected is not InvestigationStrategy.ITERATIVE:
            raise ValueError("Forced follow-up requires the iterative strategy")
        if (reasoning_prompt_variant is not None and reasoning_prompt_variant not in {
            INVESTIGATOR_FIXED_PROMPT_VERSION, INVESTIGATOR_ITERATIVE_PROMPT_VERSION,
            UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
            PROVISIONAL_CANDIDATE_PROMPT_VERSION,
            MINIMAL_CANDIDATE_PROMPT_VERSION,
        }):
            raise ValueError("Unknown reasoning prompt variant")
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or not 1 <= max_output_tokens <= 384:
            raise ValueError("Maximum output tokens must be between 1 and 384")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in
               (fixed_retrieval_size, initial_retrieval_size)):
            raise ValueError("Retrieval sizes must be integers")
        if not 1 <= fixed_retrieval_size <= 64 or not 1 <= initial_retrieval_size <= 64:
            raise ValueError("Retrieval size must be between 1 and 64")
        if isinstance(max_follow_up_retrievals, bool) or not isinstance(max_follow_up_retrievals, int):
            raise ValueError("Maximum follow-up retrievals must be an integer")
        if not 0 <= max_follow_up_retrievals <= 8:
            raise ValueError("Maximum follow-up retrievals must be between 0 and 8")
        if (isinstance(max_reasoning_calls, bool) or not isinstance(max_reasoning_calls, int)
                or not 1 <= max_reasoning_calls <= 16):
            raise ValueError("Maximum model calls must be between 1 and 16")
        if (isinstance(self.follow_up_retrieval_size, bool)
                or not isinstance(self.follow_up_retrieval_size, int)
                or not 1 <= self.follow_up_retrieval_size <= 64):
            raise ValueError("Follow-up retrieval size must be between 1 and 64")
        budget = replace(budget) if budget is not None else ResourceBudget(
            max_iterations=(max_follow_up_retrievals + 1) * 3 + 2,
            max_tool_calls=max_reasoning_calls + (max_follow_up_retrievals + 1) * 3,
            max_tokens=12_000,
            max_seconds=180,
        )
        if (isinstance(budget.max_iterations, bool) or not isinstance(budget.max_iterations, int)
                or budget.max_iterations < 0):
            raise ValueError("Controller iteration budget must be a non-negative integer")
        if isinstance(budget.max_tokens, bool) or not isinstance(budget.max_tokens, int) or budget.max_tokens < 0:
            raise ValueError("Token budget must be a non-negative integer")
        if (isinstance(budget.max_seconds, bool) or not isinstance(budget.max_seconds, (int, float))
                or not math.isfinite(budget.max_seconds) or budget.max_seconds < 0):
            raise ValueError("Time budget must be a finite non-negative number")
        if isinstance(budget.max_tool_calls, bool) or not isinstance(budget.max_tool_calls, int) or budget.max_tool_calls < 0:
            raise ValueError("Shared operation budget must be a non-negative integer")
        if (isinstance(budget.max_retries, bool) or not isinstance(budget.max_retries, int)
                or not 0 <= budget.max_retries <= 8):
            raise ValueError("Retrieval retry limit must be an integer between 0 and 8")
        if (isinstance(budget.max_cost, bool) or not isinstance(budget.max_cost, (int, float))
                or not math.isfinite(budget.max_cost) or budget.max_cost < 0):
            raise ValueError("Cost budget must be a finite non-negative number")
        for name in ("acquisition_max_seconds", "reporting_reserve_seconds", "reporting_max_seconds"):
            value = getattr(budget, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a finite non-negative number")
        requested_max_iterations = budget.max_iterations
        budget.max_iterations = max(
            budget.max_iterations,
            (max_follow_up_retrievals + 1) * (budget.max_retries + 1) + 2,
        )
        started = time.perf_counter()
        version = f"sha256:{self.corpus_sha256}"
        references = tuple(
            EvidenceReference("configured_corpus", str(row["id"]), "document", version, 0)
            for row in self.records
        )
        retriever = BM25Retriever(references, self.records, dataset_version=version, snapshot=0)
        tool = BM25EvidenceTool(
            retriever, case_id="investigation", max_top_k=64,
            max_context_records=self.max_context_records,
            max_context_bytes=self.max_context_bytes,
        )
        registry = ToolRegistry()
        registry.register(tool)
        context = ExecutionContext("investigation", version, 0, (0,))
        state = AgentState(question.strip(), context, BudgetLedger(budget))
        size = fixed_retrieval_size if selected is InvestigationStrategy.FIXED else initial_retrieval_size
        prompt_variant = reasoning_prompt_variant or (
            INVESTIGATOR_ITERATIVE_PROMPT_VERSION
            if selected is InvestigationStrategy.ITERATIVE and max_follow_up_retrievals > 0
            else INVESTIGATOR_FIXED_PROMPT_VERSION
        )
        strategy_impl = BM25InvestigationStrategy(
            tool.contract.name, "investigation", question.strip(),
            EvidenceGroundedReasoner(self.provider, max_output_tokens=max_output_tokens,
                                     prompt_variant=prompt_variant),
            top_k=size,
            follow_up_top_k=self.follow_up_retrieval_size,
            max_acquisition_rounds=max(1, max_follow_up_retrievals + 1),
            max_reasoning_calls=max_reasoning_calls,
            max_context_records=self.max_context_records,
            max_context_bytes=self.max_context_bytes,
            allow_follow_up=selected is InvestigationStrategy.ITERATIVE and max_follow_up_retrievals > 0,
            force_follow_up_once=force_follow_up_once,
            name=f"{selected.value}_investigation",
        )
        trace = ExecutionController(registry).run(state, strategy_impl)
        claims = tuple(state.decision_report.claims) if state.decision_report else ()
        answer = "\n".join(claim.text for claim in claims) if state.decision is DecisionAction.ACT else None
        elapsed = time.perf_counter() - started
        runtime: dict[str, Any] = {
            "provider": "ollama" if isinstance(self.provider, OllamaProvider) else type(self.provider).__name__,
            "model": getattr(self.provider, "model", getattr(self.provider, "model_id", self.model)),
            "endpoint": getattr(self.provider, "endpoint", None),
            "corpus_sha256": self.corpus_sha256,
            "git_commit": git_commit_sha(Path(__file__).resolve().parents[2]),
            "git_worktree_dirty": git_worktree_dirty(Path(__file__).resolve().parents[2]),
            "model_digest": None,
            "model_format": None,
            "model_quantization": None,
            "ollama_server_version": None,
            "metadata_status": "not_supported_by_provider",
            "metadata_error": None,
        }
        if isinstance(self.provider, OllamaProvider):
            try:
                metadata = self.provider.verify_model_metadata()
            except Exception as exc:  # metadata must not erase a completed investigation
                runtime.update({"metadata_status": "unavailable", "metadata_error": str(exc)[:240]})
            else:
                details = metadata.get("details")
                details = details if isinstance(details, dict) else {}
                runtime.update({"metadata_status": "available", "model": metadata.get("name", self.model),
                                "model_digest": metadata.get("digest"),
                                "model_format": details.get("format"),
                                "model_quantization": details.get("quantization_level"),
                                "ollama_server_version": metadata.get("ollama_server_version")})
        retrieval_events = [event for event in trace.events if event.event == "tool_call"]
        retry_events = [event for event in trace.events if event.event == "retry_scheduled"]
        bm25_scores: dict[str, float] = {}
        for retrieval_round in strategy_impl._rounds:
            score_rows = retrieval_round.get("bm25_scores", ())
            if isinstance(score_rows, (list, tuple)):
                for identity, score in score_rows:
                    if isinstance(identity, str) and isinstance(score, (int, float)):
                        bm25_scores.setdefault(identity, float(score))
        evidence: list[dict[str, Any]] = []
        visible_by_call: dict[str, list[int]] = {}
        for call_index, visible_ids in enumerate(strategy_impl._model_visible_calls, start=1):
            for evidence_id in visible_ids:
                if isinstance(evidence_id, str):
                    visible_by_call.setdefault(evidence_id, []).append(call_index)
        for evidence_id, (reference, record) in strategy_impl._evidence.items():
            acquired_in_round = None
            for index, row in enumerate(strategy_impl._rounds, start=1):
                acquired_ids = row.get("acquired_canonical_ids", ())
                if isinstance(acquired_ids, (tuple, list)) and evidence_id in acquired_ids:
                    acquired_in_round = index
                    break
            evidence.append({
                "evidence_id": evidence_id,
                "reference": asdict(reference),
                "content": record.get("text", json.dumps(dict(record), sort_keys=True, default=str)),
                "acquired_in_round": acquired_in_round,
                "retrieval_score": bm25_scores.get(evidence_id),
                "score_status": "raw_query_corpus_dependent_bm25" if evidence_id in bm25_scores else "unavailable",
                "model_visible_in_calls": visible_by_call.get(evidence_id, []),
            })
        generation_configuration = {
            name: {"value": getattr(self.provider, name, None),
                   "status": ("configured" if hasattr(self.provider, name)
                              and getattr(self.provider, name) is not None else "unknown_provider_default")}
            for name in ("temperature", "seed", "num_ctx", "num_predict", "timeout_seconds", "keep_alive")
        }
        generation_configuration["stream"] = {"value": False, "status": "configured_application_setting"}
        generation_configuration["think"] = {"value": False, "status": "configured_application_setting"}
        generation_configuration["application_output_token_limit"] = {
            "value": max_output_tokens, "status": "configured_application_limit",
        }
        provider_output_limit = getattr(self.provider, "num_predict", None)
        generation_configuration["provider_output_token_limit"] = {
            "value": provider_output_limit if isinstance(provider_output_limit, int)
                and not isinstance(provider_output_limit, bool) else None,
            "status": "configured_provider_limit" if isinstance(provider_output_limit, int)
                and not isinstance(provider_output_limit, bool)
                else "unknown_provider_limit",
        }
        generation_configuration["effective_output_token_limit"] = {
            "value": min(max_output_tokens, provider_output_limit)
                if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool)
                else max_output_tokens,
            "status": "application_and_provider_limits" if isinstance(provider_output_limit, int)
                and not isinstance(provider_output_limit, bool) else "application_request_limit_provider_unknown",
        }
        execution_configuration = {
            "strategy": selected.value,
            "model": runtime["model"],
            "observed_model_digest": runtime["model_digest"],
            "provider": runtime["provider"],
            "runtime_version": runtime["ollama_server_version"],
            "corpus_sha256": self.corpus_sha256,
            "retrieval_implementation": "BM25Retriever",
            "fixed_retrieval_size": fixed_retrieval_size if selected is InvestigationStrategy.FIXED else None,
            "initial_retrieval_size": initial_retrieval_size if selected is InvestigationStrategy.ITERATIVE else None,
            "follow_up_retrieval_size": self.follow_up_retrieval_size,
            "max_follow_up_retrievals": max_follow_up_retrievals if selected is InvestigationStrategy.ITERATIVE else 0,
            "force_follow_up_once": force_follow_up_once,
            "forced_follow_up_query_rule": (
                "question-evidence-content-terms-v2: question plus up to four highest-frequency terms from evidence content; adapter prefixes removed"
                if force_follow_up_once else None
            ),
            "max_model_calls": max_reasoning_calls,
            "shared_operation_limit": budget.max_tool_calls,
            "max_retries": budget.max_retries,
            "max_controller_iterations": budget.max_iterations,
            "requested_max_controller_iterations": requested_max_iterations,
            "max_context_records": self.max_context_records,
            "max_context_bytes": self.max_context_bytes,
            "effective_budget": asdict(budget),
            "configured_application_output_token_limit": max_output_tokens,
            "provider_output_token_limit": provider_output_limit if isinstance(provider_output_limit, int)
                and not isinstance(provider_output_limit, bool) else None,
            "effective_output_token_limit": min(max_output_tokens, provider_output_limit)
                if isinstance(provider_output_limit, int) and not isinstance(provider_output_limit, bool)
                else max_output_tokens,
        }
        prompt_identity = {
            "version": strategy_impl.reasoner.prompt_variant,
            "content_sha256": strategy_impl.reasoner.prompt_content_sha256,
            "configuration": {"strategy": selected.value},
        }
        return InvestigationResult(
            question.strip(), selected.value,
            state.decision.value if state.decision else "DEFER", answer,
            state.decision_reason, state.decision_explanation, claims, trace,
            {"provider_invocations": strategy_impl._reasoning_calls,
             "successful_provider_responses": strategy_impl._provider_responses,
             "invalid_model_outputs": strategy_impl._invalid_model_outputs,
             "failed_provider_invocations": strategy_impl._provider_failures,
             "pre_execution_rejections": strategy_impl._pre_execution_rejections,
             "reasoning_requests": strategy_impl._reasoning_requests,
             "shared_operations_used": state.budget.tool_calls,
             "retrieval_attempts": len(retrieval_events) + len(retry_events),
             "completed_retrievals": sum(1 for event in retrieval_events if event.success),
             "failed_retrievals": sum(1 for event in retrieval_events if event.success is False) + len(retry_events),
             "retrieval_retries": len(retry_events),
             "model_calls": strategy_impl._reasoning_calls,
             "retrieval_calls": len(retrieval_events) + len(retry_events),
             "tokens": (strategy_impl._reported_reasoning_tokens
                        if strategy_impl._unknown_reasoning_usage_count == 0 else None),
             "known_token_subtotal": strategy_impl._reported_reasoning_tokens,
             "token_measurement_available": strategy_impl._reasoning_calls > 0
             and strategy_impl._unknown_reasoning_usage_count == 0,
             "reported_token_usage_incomplete": strategy_impl._unknown_reasoning_usage_count > 0,
             "unknown_token_usage_calls": strategy_impl._unknown_reasoning_usage_count,
             "reasoning_latency_seconds": strategy_impl._reasoning_latency_seconds,
             "latency_measurement_scope": "provider inference calls only",
             "elapsed_seconds": elapsed,
             "cost": None,
             "cost_measurement_available": False,
             "evidence_count": len(state.evidence),
             "budget": asdict(budget)},
            runtime,
            dict(strategy_impl._model_uncertainty) if strategy_impl._model_uncertainty else None,
            elapsed, execution_configuration, generation_configuration,
            prompt_identity, tuple(evidence), state.provisional_candidate,
        )
