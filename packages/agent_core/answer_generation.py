"""Minimal evidence-grounded answer generation for paired downstream experiments."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .controller import ExecutionTrace, TraceEvent
from .providers import LLMProvider, LocalProviderError, ProviderRequest
from .reasoning import (
    INVESTIGATOR_FIXED_PROMPT_VERSION,
    INVESTIGATOR_FIXED_SYSTEM_PROMPT,
    REASONING_PROVIDER_SCHEMA_VERSION,
    estimate_prompt_size,
    reasoning_provider_schema,
)

ANSWER_GENERATION_PROMPT_VERSION = "ua005a-concise-answer-v1"
ANSWER_GENERATION_SCHEMA_VERSION = "ua005a-answer-schema-v1"
UA006A_DIRECT_ANSWER_PROMPT_VERSION = "ua006a-direct-answer-v1"
UA006A_DIRECT_ANSWER_SCHEMA_VERSION = "ua006a-direct-answer-schema-v1"
ANSWER_GENERATION_SYSTEM_PROMPT = (
    "Return only one compact JSON object matching the schema. Give a short, direct answer to the question "
    "using the visible evidence. If the evidence does not support a meaningful answer, use null. Cite only "
    "visible evidence aliases that support the answer. Do not repeat the question, cite unseen evidence, "
    "provide confidence, recommend actions, or include a long rationale."
)
ANSWER_GENERATION_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "answer": {"type": ["string", "null"]},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}, separators=(",", ":"))
UA006A_DIRECT_ANSWER_SYSTEM_PROMPT = (
    "Return only one compact JSON object matching the schema. Give the shortest direct answer that fully "
    "addresses the question using the visible evidence. For a yes-or-no question, put only Yes or No in "
    "the answer field. For a question asking for an entity, date, number, location, or other value, return "
    "that requested value concisely. Put citations in the separate citations field and cite only visible "
    "evidence aliases that support the answer. If the evidence is inadequate for a meaningful answer, set "
    "answer to null. Do not repeat the question, add explanatory clauses, provide confidence, recommend "
    "actions, or include a reasoning trace."
)
UA006A_DIRECT_ANSWER_SCHEMA = ANSWER_GENERATION_SCHEMA


@dataclass(frozen=True)
class AnswerGenerationResult:
    """One model response, kept distinct from semantic correctness and policy."""

    answer: str | None
    candidate_status: str
    citations: tuple[str, ...]
    citation_aliases: tuple[str, ...]
    citations_present: bool
    citations_valid_visible: bool | None
    operationally_accepted: bool
    execution_status: str
    validation_status: str
    prompt_version: str
    prompt_sha256: str
    schema_version: str
    schema_sha256: str
    evidence_sha256: str
    request_sha256: str
    model_id: str | None
    response_finish_reason: str | None
    raw_model_output: str | None
    token_usage: Mapping[str, Any]
    latency_seconds: float | None
    request_elapsed_seconds: float
    error: str | None
    trace: tuple[Mapping[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _integer_metadata(metadata: Mapping[str, str], key: str) -> int | None:
    value = metadata.get(key, "")
    return int(value) if value.isdigit() else None


def _visible_evidence(evidence: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, str]], dict[str, str]]:
    prompt_rows: list[dict[str, str]] = []
    aliases: dict[str, str] = {}
    for index, item in enumerate(evidence, 1):
        identifier = item.get("evidence_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Each visible evidence record requires a stable evidence_id")
        text = item.get("content", item.get("text"))
        if not isinstance(text, str):
            raise ValueError("Each visible evidence record requires string content")
        alias = f"E{index}"
        aliases[alias] = identifier
        prompt_rows.append({"alias": alias, "evidence_id": identifier, "text": text})
    if not prompt_rows:
        raise ValueError("Answer generation requires at least one visible evidence record")
    return prompt_rows, aliases


def _failure_usage(error: LocalProviderError) -> dict[str, Any]:
    prompt = _integer_metadata(error.metadata, "prompt_eval_count")
    completion = _integer_metadata(error.metadata, "eval_count")
    duration_ns = _integer_metadata(error.metadata, "total_duration_ns")
    known = prompt is not None or completion is not None
    return {"prompt_tokens": prompt, "completion_tokens": completion,
        "total_tokens": (prompt or 0) + (completion or 0) if known else None,
        "usage_known": known, "usage_components_known": {"prompt": prompt is not None,
            "completion": completion is not None},
        "provider_total_duration_ns": duration_ns}


def _answer_prompt_parts(question: str, evidence: Sequence[Mapping[str, Any]], prompt_version: str
                         ) -> tuple[str, str, str, list[dict[str, str]], dict[str, str], list[dict[str, str]]]:
    supported_prompts = {ANSWER_GENERATION_PROMPT_VERSION, INVESTIGATOR_FIXED_PROMPT_VERSION,
        UA006A_DIRECT_ANSWER_PROMPT_VERSION}
    if prompt_version not in supported_prompts:
        raise ValueError(f"Unsupported answer prompt version: {prompt_version}")
    if prompt_version == ANSWER_GENERATION_PROMPT_VERSION:
        system_prompt = ANSWER_GENERATION_SYSTEM_PROMPT
        output_schema = ANSWER_GENERATION_SCHEMA
        schema_version = ANSWER_GENERATION_SCHEMA_VERSION
    elif prompt_version == UA006A_DIRECT_ANSWER_PROMPT_VERSION:
        system_prompt = UA006A_DIRECT_ANSWER_SYSTEM_PROMPT
        output_schema = UA006A_DIRECT_ANSWER_SCHEMA
        schema_version = UA006A_DIRECT_ANSWER_SCHEMA_VERSION
    else:
        system_prompt = INVESTIGATOR_FIXED_SYSTEM_PROMPT
        output_schema = reasoning_provider_schema(INVESTIGATOR_FIXED_PROMPT_VERSION)
        schema_version = REASONING_PROVIDER_SCHEMA_VERSION
    visible, aliases = _visible_evidence(evidence)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps({"question": question,
            "visible_evidence": visible}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
    ]
    return system_prompt, output_schema, schema_version, visible, aliases, messages


def estimate_evidence_answer_prompt_tokens(question: str, evidence: Sequence[Mapping[str, Any]], *,
                                           prompt_version: str = UA006A_DIRECT_ANSWER_PROMPT_VERSION) -> int:
    """Return the project's documented byte-based estimate for an answer request."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Answer question must be non-empty")
    _, schema, _, _, _, messages = _answer_prompt_parts(question, evidence, prompt_version)
    return estimate_prompt_size(messages, schema)[1]


def generate_evidence_answer(provider: LLMProvider, question: str,
                             evidence: Sequence[Mapping[str, Any]], *,
                             max_output_tokens: int = 384,
                             prompt_version: str = ANSWER_GENERATION_PROMPT_VERSION,
                             timeout_seconds: float | None = None) -> AnswerGenerationResult:
    """Generate one concise answer candidate independently of confidence/action policies."""
    # Imported lazily because uncertainty.py shares evaluation_runner, which
    # imports Investigator; keeping the validator at call time avoids a cycle.
    from .uncertainty import structural_candidate_status
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Answer question must be non-empty")
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or not 1 <= max_output_tokens <= 384:
        raise ValueError("Answer output limit must be between 1 and 384 tokens")
    if timeout_seconds is not None and (not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool) or timeout_seconds <= 0):
        raise ValueError("Answer timeout must be a positive number of seconds")
    system_prompt, output_schema, schema_version, visible, aliases, messages = _answer_prompt_parts(
        question, evidence, prompt_version)
    evidence_hash = _hash_json(visible)
    request_hash = _hash_json({"messages": messages, "schema": output_schema,
        "max_output_tokens": max_output_tokens})
    request = ProviderRequest(system=system_prompt, objective=question,
        context={"messages": messages}, output_schema=output_schema,
        max_tokens=max_output_tokens, timeout_seconds=timeout_seconds)
    prompt_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    started = time.perf_counter()
    response = None
    error: LocalProviderError | None = None
    try:
        response = provider.generate(request)
    except LocalProviderError as exc:
        error = exc
    request_elapsed = time.perf_counter() - started
    latency: float | None = None

    answer: str | None = None
    citation_aliases: tuple[str, ...] = ()
    canonical_citations: tuple[str, ...] = ()
    citations_present = False
    citations_valid: bool | None = None
    candidate_status = "unavailable"
    validation_status = "provider_failure"
    execution_status = "provider_failure"
    raw_output: str | None = None
    finish_reason: str | None = None
    model_id: str | None = None
    token_usage: dict[str, Any] = {"prompt_tokens": None, "completion_tokens": None,
        "total_tokens": None, "usage_known": False,
        "usage_components_known": {"prompt": False, "completion": False}}
    failure_message: str | None = None
    if error is not None:
        raw_output = error.raw_output or None
        metadata_hash = error.metadata.get("request_sha256")
        if metadata_hash:
            request_hash = metadata_hash
        token_usage = _failure_usage(error)
        if token_usage.get("provider_total_duration_ns") is not None:
            latency = float(token_usage["provider_total_duration_ns"]) / 1_000_000_000
        failure_message = str(error)
        if error.stage == "generation_limit":
            execution_status = "generation_limit"
            validation_status = "generation_limit"
        elif error.stage in {"request", "request_capture"}:
            validation_status = "provider_transport_failure"
        else:
            execution_status = "invalid_provider_response"
            validation_status = f"provider_{error.stage}"
    else:
        assert response is not None
        model_id = response.model_id
        request_hash = response.metadata.get("request_sha256", request_hash)
        raw_output = response.raw_output or json.dumps(dict(response.structured), ensure_ascii=False)
        finish_reason = response.finish_reason
        prompt_tokens = _integer_metadata(response.metadata, "prompt_eval_count")
        completion_tokens = _integer_metadata(response.metadata, "eval_count")
        token_known = prompt_tokens is not None or completion_tokens is not None or response.tokens > 0
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0) if token_known else None
        if total_tokens is None and response.tokens > 0:
            total_tokens = response.tokens
        total_duration_ns = _integer_metadata(response.metadata, "total_duration_ns")
        provider_seconds = total_duration_ns / 1_000_000_000 if total_duration_ns is not None else None
        latency = provider_seconds
        token_usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": total_tokens, "usage_known": token_known,
            "usage_components_known": {"prompt": prompt_tokens is not None,
                "completion": completion_tokens is not None},
            "provider_total_duration_ns": total_duration_ns}
        model_id = response.model_id
        value = response.structured
        if prompt_version in {ANSWER_GENERATION_PROMPT_VERSION, UA006A_DIRECT_ANSWER_PROMPT_VERSION}:
            answer_value = value.get("answer")
            citation_value = value.get("citations")
            valid_contract = ("answer" in value and (answer_value is None or isinstance(answer_value, str))
                and isinstance(citation_value, list) and all(isinstance(item, str) for item in citation_value))
        else:
            decision_value = value.get("decision")
            claims_value = value.get("claims")
            valid_contract = isinstance(decision_value, str) and decision_value in {"ACT", "DEFER", "ESCALATE"}
            valid_contract = valid_contract and isinstance(claims_value, list) and all(
                isinstance(claim, dict) and isinstance(claim.get("text"), str) and
                isinstance(claim.get("evidence_aliases"), list) and
                all(isinstance(alias, str) for alias in claim["evidence_aliases"])
                for claim in claims_value)
            answer_value = ("\n".join(str(claim["text"]).strip() for claim in claims_value
                if str(claim["text"]).strip()) or None) if decision_value == "ACT" and isinstance(claims_value, list) else None
            citation_value = [alias for claim in claims_value if isinstance(claim, dict)
                for alias in claim.get("evidence_aliases", [])] if isinstance(claims_value, list) else None
        if not valid_contract:
            execution_status = "invalid_output"
            validation_status = "invalid_answer_schema"
            candidate_status = "invalid_schema"
        else:
            execution_status = "successful_provider_response"
            answer = answer_value.strip() if isinstance(answer_value, str) else None
            if answer is not None and answer.casefold() == "null":
                answer = None
            citation_aliases = tuple(item for item in citation_value if isinstance(item, str)) \
                if isinstance(citation_value, list) else ()
            citations_present = bool(citation_aliases)
            candidate_status = ("literal_null_unavailable" if isinstance(answer_value, str)
                and answer_value.strip().casefold() == "null" else
                structural_candidate_status(answer, question, tuple(aliases)))
            citations_valid = bool(citation_aliases) and all(item in aliases for item in citation_aliases)
            canonical_citations = tuple(aliases[item] for item in citation_aliases if item in aliases)
            validation_status = ("candidate_unavailable" if answer is None else
                "structurally_invalid_candidate" if candidate_status != "structurally_valid" else
                "missing_citations" if not citations_present else
                "invalid_or_invisible_citations" if not citations_valid else "valid_visible_citations")

    accepted = (execution_status == "successful_provider_response" and candidate_status == "structurally_valid"
                and citations_valid is True)
    event = TraceEvent(iteration=1, event="answer_generation", actor="reasoner",
        purpose="concise evidence-grounded answer candidate", success=(error is None),
        failure_code=None if error is None else f"provider_{error.stage}",
        evidence_count=len(visible), decision="candidate" if answer else "unavailable",
        evidence_ids=tuple(item["evidence_id"] for item in visible),
        canonical_evidence_ids=tuple(item["evidence_id"] for item in visible),
        prompt_version=prompt_version, prompt_content_sha256=prompt_hash,
        rendered_prompt_sha256=request_hash,
        provider_invoked=error is None or error.stage != "request_capture", requested_operations=1,
        provider_response_received=(response is not None or (error is not None and
            error.stage not in {"request", "request_capture"})), validation_outcome=validation_status,
        raw_model_output=raw_output, visible_evidence_ids=tuple(item["evidence_id"] for item in visible),
        input_tokens=token_usage["prompt_tokens"], output_tokens=token_usage["completion_tokens"],
        total_tokens=token_usage["total_tokens"], token_usage_known=token_usage["usage_known"],
        reasoning_latency_seconds=latency)
    return AnswerGenerationResult(answer, candidate_status, canonical_citations, citation_aliases,
        citations_present, citations_valid, accepted, execution_status, validation_status,
        prompt_version, prompt_hash, schema_version,
        hashlib.sha256(output_schema.encode("utf-8")).hexdigest(), evidence_hash,
        request_hash, model_id, finish_reason, raw_output, token_usage, latency, request_elapsed,
        failure_message, tuple(ExecutionTrace("answer_generation", [event]).serialise()))
